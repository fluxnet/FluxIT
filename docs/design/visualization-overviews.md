# Read-only overview products

`visualization_overview` consumes stored reference products for time maps,
daily patterns, relationships, binned ogives and assessment responses.
It changes no existing reduction or processing algorithm.

`read_overview(store, ViewRequest, kind)` returns `Map` and `CurvePanel`
products plus messages, tables and onboarded metadata events. Map values
are Y rows by time columns; edges are authoritative. Frequency-map Y
coordinates are log10 Hz. Contributor counts and HF memberships support
linked navigation without numerical selection logic in a GUI.

Quality separates occupancy, reference n_valid/n_total percentages and a
selected recorded QC field, with no invented pass thresholds. `n_valid` is
the samples measured and kept by the reduction's screening, counted before
its gap interpolation (recipe v13; before, the filled samples counted too
and a gappy slot read 100 %). Missing is
NaN. Custom picks do not turn omitted slots into gaps. At most 1024 time
cells aggregate finite means and counts. Quality is bounded at 200,000
half-hours. Daily summaries use 48-by-day accumulators instead of a
48-by-sample matrix. Density memberships group cell IDs once instead of
rescanning all observations for every cell.

Time-resolved products align their actual common coordinate support via
the existing ensemble contract. Cospectral signs and pair lag direction
are retained. Existing solar logic classifies interval midpoints.
Candidate/applied lags are drawn beside the correlation map, whose
cross-correlations are taken before the time-lag compensation (recipe
v33, fluxit-140), so a peak sits at the lag found; up to v32 they were
the residual after compensation and peaked at zero.
A slot whose lag fell back -- the covariance peak on the search window's
edge, or no covariance at all -- is not a candidate peak: its
`timelag_actual` holds the edge or the fallback. The summary keeps the
step's `timelag_method`, not its `TIMELAG_DECISION`; under the reduction's
pinned covmax without inheritance, method `default` is exactly the
decisions `edge_nominal` and `nocov_nominal` (`optimized_default` is the
same under `optimized`). Such slots leave the `actual` trace and form a
`fallback · <col>` trace carrying the lag applied; the trace is absent
when the selection has no fallback.

Daily cycles group half-hours of the station's local standard time and
report median, 10th/90th percentiles and finite counts. Daily maps show
finite means of reference interval summaries or native biomet
observations, one column per local day. The clock is the offset the output
uses (`timeline._resolve_utc_offset`, as `run._site_utc_offset_s` reads
it), from the metadata timeline, the slot's own state for each time:
`Site.utc_offset` where the state declares it, else the standard-time
offset of the time zone at `Site.latitude` / `Site.longitude` (csi-week
declares none and is UTC-06:00, fluxit-235); the hour axes are labelled
with the zone (`Hour (UTC+01:00)`) and the caption names it, and says
`inferred from the station's position` when it was. Map edges stay UTC instants -- the station's local midnights -- so
every map shares one time base, and `Map.clock_offset` carries the offset
(seconds east of UTC) for a client that labels local dates. Binning a
local day on UTC days split it into two columns (walk finding 075/64).
When the timeline gives no single offset for the selection -- no
timeline, a state with neither the key nor a position, or an offset that changes inside the
selection -- the pattern stays on UTC (`Hour (UTC)`, `clock_offset`
None) and the caption says why (`UTC clock: ...`): one hour-of-day axis
never mixes two clocks. The reason is not a message, because a client
shows messages as the station's information line and a store without an
offset is not a fault.
`ViewRequest.bounds` (`(start, end)`, UTC epoch seconds, as a UI's
other reads take a period) cuts the daily pattern to the observations
starting inside `[start, end)`, so it follows the period a page shows; a
biomet request may give the bounds without `months` and reads the UTC
months they span (fluxit-235). Without bounds the pattern is of every
interval or month read.
HF sample indices are not dates.
Relationships join coordinates, retain finite pairs and expose counts.

Ogives approximate signed tail integration of stored f*S or f*Co against
ln(f) by trapezoidal interpolation between finite observed centres.
Unobserved tails are omitted; results are not forced to match independent
FFT covariance or labelled exact full-spectrum integration. Tests use
constant signed frequency-weighted spectra with analytic integrals.

Spectra by stability (`visualization_stability.stability_spectra(store,
ViewRequest)`, fluxit-238) take the maps' own request -- one or two
columns, the half-hours (`periods`, or else `bounds`), the averaging
period, the day/night condition -- and give the median spectrum of each
column (`f S(f)` over `fft_var_<col>`) and the pair's median cospectrum
(`f Co(f)` over `fft_cov_<x>_<y>`, so a downward flux's cospectrum is
positive too), with their 25th and 75th percentiles and, per frequency,
how many half-hours have a value there. The classes are fluxit's own by
the reduction's z/L (`stability`): unstable below -0.1, near-neutral from
-0.1 to below 0.1, stable from 0.1 (`assess_api.MODEL_SET_CLASSES`,
D11302; a test keeps the copy equal). A half-hour without a z/L or a
positive `wind_speed` is in no class. `normalised` holds each class in
f(z-d)/U and the stable class split at z/L 0.3 and 1 (D13581); `natural`
holds each class in Hz followed by its three wind-speed sub-classes, at
the class's own terciles of U (D13582). Natural frequency keeps the
reduction's log bins, at the median of the stored centres, from the
period's most common bin layout (a half-hour on another layout is left
out and a message says so; D13584). Normalised frequency multiplies each
half-hour's centres by its (z-d)/U -- z of the pair's sonic, d from its
metadata state as a run builds them -- and averages its values into log
bins as fine as the stored ones, on a lattice of whole fractions of a
decade; nothing is interpolated across an empty bin (D13583).
Each group also carries the model curves fluxit has (`MODELS`, each by
key, name and author, so a client can offer several): today one, the
Kaimal model cospectrum as Moncrieff et al. (1997) give it
(`cospectral_models.cospectrum_kaimal`, the curve the moncrieff97
correction integrates), in its scalar form for w with any variable but u
and v and its momentum form for w and u (`model_form`; none for one
column, D13586). It is evaluated, never fitted, at the group's median z/L
and wind speed and the median of its half-hours' z and d: in normalised
frequency at f(z-d)/U itself, where it depends on z/L alone.

Assessment views read saved classes/status and identity, using existing
empirical IIR/phase functions. Unresolved cutoffs are not plotted as
measured responses; carried classes are labelled. Observed fitting
ensembles are absent from JSON and are not fabricated. Viewing a response
changes no correction settings.

Events compare resolved store states, excluding the initial state, and
use the first onboarded slot carrying each change. They are not pending
journal edits or a causal attribution. Tests prove values, signs, missing
cells, counts, membership and a bytewise read-only boundary.
