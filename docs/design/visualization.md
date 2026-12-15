# Read-only visualization products

`fluxit.visualization` is the numerical/read boundary for plotting clients.
It does not introduce a GUI or modify the reference reduction. A
`ViewRequest` selects one/two physical variable IDs and one/many UTC
intervals, or native biomet months. `read_view` returns exact measurement
traces or reference interval statistics, distributions, spectra,
correlations, preview tables and optional wind diagnostics.

Summary, spectra and correlation readers project requested columns and
months. Each frequency and lag array is authoritative. Display ensembles
use a median with 10-90, 20-80, 30-70 and 40-60 percentile bands on the
common coordinate domain, without extrapolation. They are distinct from
the scientific assessment's classification ensembles. Coherence uses
arithmetic ensemble cross-/auto-spectra through `xspectra.coherence`;
phase and displayed lag adjustments use the same module's conventions.
The cross-correlation lag direction follows the caller's variable order.

The histogram includes every finite selected value. A Silverman KDE uses
at most approximately 20,000 regularly spaced values for a large display
selection; the trace and histogram remain unchanged. Multi-interval
distributions describe interval means or FFT covariances, not pooled HF
samples. Statistics and units identify the displayed quantity.
For a two-variable comparison, each histogram/KDE is explicitly scaled to
its own peak and labelled relative density, so unlike units can be compared
without sharing a misleading physical density scale. A constant channel's
histogram is centred on its actual value. Statistics carry their units and
basis. The primary sonic's interval means use the preserved pre-rotation
wind vector; scalar means use the reference summary. This avoids presenting
double-rotation's near-zero W as a useful measured mean wind.

The ACF marker is the first positive-lag 1/e crossing, interpolated on the
stored lag grid. It is called decay time, not integral time scale. No
crossing means unavailable; the edge of the available lag window is not
invented as a crossing. Stored reference correlations extend only as far
as the reduction wrote them (currently up to +/-20 seconds).

`DiagnosticView.noise` gives, per requested high-frequency column, its
instrument white noise by Lenschow, Wulfmeyer & Senff (2000) as a
`WhiteNoise` (fluxit-247; `DESIGN.md` *Instrument white noise*, D39). Every
half-hourly value is the reduction's (`correlations/`: `ACV_<col>`,
`NOISE_*_<col>`), never recomputed. Over more than one half-hour (`median`)
the view takes the median autocovariance lag by lag, over the half-hours
whose series was measured (not `no_series` nor `too_few_measured`) and
whose sampling rate most of them share, fits it the same way, in the form
the reduction fitted them with (`form`, from `NOISE_FORM_<col>`: `linear`
by default, `two_thirds` on request, D40; judging a
fit above R(0) by the half-hours' median standard error, times
sqrt(pi/2) over the square root of their number: the standard error of a
median), and gives the median of the half-hourly noise variances and
standard deviations beside it. Over one half-hour it gives that
half-hour's own curve and the reduction's own fit. `fit_lags` are the lags
the fit used; the curve stops at `ViewRequest.lag_window`, as the ACF does,
and the fit does not depend on it. The half-hourly values (`periods`,
`variances`, `stds`, `r0s`, `cs`, `fitted_lags`, `ses`, `reasons`,
`forms`) come with them, one per half-hour drawn. Units: `unit` is the
column's stored unit; the autocovariance, variances, R0 and standard errors
are in unit squared, C in unit squared per s under `linear` and per s^(2/3)
under `two_thirds`, lags in seconds.
`tests/test_visualization_noise.py`.

Normalized frequency uses the existing slot-context resolution of sonic
height and displacement height, including the engine's canopy rule.
Unknown normalization context produces an explanation, never an implicit
height or wind speed. Day/night conditioning uses FluxIT's solar function
at the interval midpoint and the interval's own stored site metadata.

Wind scatter retains jointly valid component samples. Multi-interval wind
uses pre-rotation vectors from the reference summary and the existing
planar-fit assessment, with its own selection and unresolved results.
These are previews: no rotation method, metadata or saved assessment is
changed by looking at a chart.

Tests in `tests/test_visualization.py` use a fabricated engine store and
known products to verify units, exact values, covariance, pair signs,
normalization, conditioning, interpolation, missing products and the
read-only boundary. The existing reduction and science remain unchanged.

## November 6: bounded traces and display lags

ViewRequest.trace_mode defaults to means for existing callers. A UI may
opt into samples: bounded_traces reads only requested columns through
Store.read_slot_columns, one five-minute chunk at a time. One global
stride limits a selection to one half-hour's nominal sample count (18,000
at 10 Hz, 36,000 at 20 Hz), preserving values without block averaging.
UTC is reconstructed from chunk start and metadata sample frequency;
missing metadata falls back to observed counts. NaN separators preserve
missing chunks and excluded intervals. A cancellation callback is checked
between chunks; cached Arrow handles are released after the read.
Spectra/correlations still use full existing reference products, never the
displayed subsample. ACF and temporal ACF maps retain nonnegative lags;
CCF remains two-sided. Stored products and numerical reduction are unchanged.

onboard_progress.ReadProgress collects a queue message after each raw-file
read attempt. A manager queue serves process workers; a standard queue
serves serial reads. Its consumer logs intermediate counts independently
of deterministic pool.map daily writes. The collector and manager shut
down after workers. This instrumentation changes no ingest calculations.
## Adaptive display averages

ViewRequest.viewport is an optional half-open UTC interval. A UI may
opt into trace_mode=averages. visualization_traces.adaptive_traces projects
only requested columns from overlapping five-minute chunks, divides the
available sample count into consecutive blocks and averages finite values.
It allocates a half-hour's budget proportionally across contiguous runs;
gap boundaries and sample-rate changes separate runs. Fractional ratios
retain the target point count without combining values across gaps.
At or below one half-hour's available sample count, each block is one
sample. UTC coordinates are block-centre means of reconstructed chunk
sample clocks. Existing source measurements and reference products never
change. Samples mode remains available.

read_trace_view returns only visible traces, distributions and tables. It
uses the existing day/night condition and checks cancellation between
chunks, releasing Arrow handles afterwards. Clients debounce requests and
discard stale results, keeping spectral/correlation/ogive selection fixed.
A UI does not derive these numerical values itself. The earlier samples
reader remains compatible; ViewRequest's default means mode is unchanged.

Ogive CurvePanel now also exposes its engine Ensemble, allowing the same
individual-trace and nested-band rendering as spectra and correlations.

## One half-hour through a project's steps

slot_trace.trace_slot(store_dir, slot_utc, project) is the step plots'
source (fluxit-137). It prepares the slot as a run from the store does --
the tilt and the spectral method a project leaves unnamed resolved as
run.main resolves them (fluxit-231) -- and runs it through run.slot_task's own helpers (_fresh_raw_phase,
_run_downstream, _slot_output), with the raw loop's hooks off and an
observer that copies the frame's numeric columns after every step. Each
StepTrace holds before/after (the next step's before is the same object),
the removed/filled/changed masks and difference(column), and the keys the
step wrote to the slot's results. The SlotTrace adds the first
anemometer's time lags (window, lag found, applied), QC statistics and
SSITC flags, spectral factors, thermodynamics and the output row in output
units. It writes nothing: no cache, assessment, dump or plugin; notes say
where a run would differ (an assessment it would make first, the plugins,
the storage terms). Its row equals the run's on a fixture and on station
long (fluxit-137), and for a project naming no method on a fixture and on
csi-week (fluxit-231).

The physical screen's results carry, beside each column's count
nrex.abslim.<col>, the bounds it compared the column against:
abslim.min.<col> and abslim.max.<col>, in the column's unit as the screen
read it (a cell temperature in °C where the logger wrote °C). Where the
joint wind-speed check screened U and V they are abslim.min.WS and
abslim.max.WS, and U and V have none of their own. A bound whose column
declares no unit comes out dimensionless, like the counts. They are not
output columns: run._map_output_labels drops the abslim. prefix
(fluxit-141).


## Normalized ogives and station display context

ViewRequest.normalize_ogive defaults false. When requested, ogive_view divides
an interval's cumulative binned integral by its stored FFT variance or signed
FFT covariance before forming the ensemble. Missing, nonfinite, zero and
numerically negligible covariance normalizers are omitted with a message;
negative variances are rejected. Observed bins omit unobserved tails, so the
low-frequency endpoint is not forced to one. This is display processing;
stored spectra and pipeline calculations are unchanged.

visualization_clock.clock_context returns merged UTC intervals with their
station offset plus night intervals from derive_night_swin's zero
potential radiation at ten-minute midpoints. The offset is resolved as the
output and the daily pattern resolve it: the state's declared
Site.utc_offset, else the standard-time offset of the time zone at
Site.latitude / Site.longitude; a state with neither has none.
Coordinates must be finite and within geographic bounds for night shading.
Missing metadata supplies neither an offset nor night shading. Results are cached by store, metadata file identity and
periods; callers receive a separate dictionary. UI local standard time shifts
labels and tick placement only, retaining UTC selection coordinates and
without inferring daylight-saving time.

ViewRequest.ogive_normalization defaults to "fft", preserving that API.
An explicit "integral" divides the signed cumulative curve by its own
low-frequency endpoint, reaching one for the represented Welch spectral band.
Near-zero cancellation is rejected relative to the curve's absolute increments.
A UI may choose integral normalization and label it Fraction of integral.
Neither mode changes stored products, reduction recipes or pipeline settings.

Ogive ensembles retain the outer frequency endpoints rather than cropping
every curve to their intersection. Each interval contributes only within its
own measured spectral band; outside it remains missing. The reference grid is
the densest native grid plus the outer endpoints, keeping allocation bounded
by a single input grid. Pointwise medians/bands use finite contributors and
CurvePanel.counts records their actual number at each frequency. This preserves
unit low-frequency endpoints for integral-normalized curves when a short
interval lacks the lower frequencies present in the rest. Other diagnostic
ensembles retain their common-domain default.

visualization_coverage.read_variable_coverage returns a bounded Map of finite
measurement availability, with one row per raw/physical-biomet column. Any
finite value marks its recorded half-hour occupied; gaps remain zero. Biomet
uses native start timestamps. Grouped cells divide occupied half-hours by all
half-hours in the represented record span. This is not QC or sample completeness.
Projected HF reads are cancellable between intervals; native handles close in
finally, under the same visualization read lock. No store writes occur. The
lock is held for the manifest and biomet read, then for one half-hour at a
time (task 133), not for the whole record.

An HF half-hour is answered from the parquet footer, not the samples (task
133): a half-hour is whole chunks, each one row group, and each column chunk's
statistics say whether it holds a finite value. A null count equal to the
chunk's rows says no; a non-null plain integer or boolean chunk says yes; a
float chunk says yes when its min or max is finite and short of the type's
largest value, because pyarrow skips NaN and starts min/max at that bound (a
chunk of NaN and +inf is written with min = DBL_MAX). Anything else (stored
NaN only, inf only, strings, no statistics) is decoded, those chunks and those
columns only, and tested as before. On station long (2,920 half-hours, ten
columns, every chunk decided by its statistics) the view went from 15.3 s to
0.7 s with the same Map. No index is written: onboarding derives nothing.


## How far a read is (task 130)

ViewRequest.progress is an optional callable `progress(done, total, unit)`.
Every view a client reads calls it as it goes: read_view (biomet, one
interval, many, covariances, the wind view, the trace), read_trace_view, each
read_overview kind, read_meteo (`progress=` keyword), metadata_events
(`progress=` keyword) and read_variable_coverage (`progress=` keyword, task
133: one stage, `half-hours`, the stored half-hours as each is answered). A
read goes through stages, each in one unit word:
`summary files`, `spectra files` and `correlation files` (one per month),
`spectra` and `correlations` (intervals, as each is used), `variables` (one
interval's measurements, or the wind view's three components), `months`
(biomet), `chunks` (five-minute store chunks of a trace), `metadata changes`
and `assessment classes`. A stage's first call has done 0 and its count
rises by one to its total; the view's last call ends its last stage, unless
it was cancelled. A stage that cannot know its total passes None until its
last call, which gives the count reached (`visualization.counted`); no
current stage needs that. A view that returns only a message, having read
nothing, reports nothing.

The hook runs on the reading thread, inside the read lock (the coverage view:
between two holds of it, since it takes the lock one half-hour at a time and
lets another view's read in between): it must return at once and must not
read the store. It is a callback rather than log lines
because Viz calls these functions in its own process, on a worker thread;
there is no log stream between them. Without a hook nothing is reported and
`counted` returns its items unchanged. What a view returns is the same with
or without a hook (tests/test_visualization_progress.py).
