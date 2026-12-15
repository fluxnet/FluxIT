# `fluxit assess changes` — design decisions

Status: **implemented 2026-09-22** (`steps/flux/changes.py`, `changes_io.py`,
`fluxit assess changes`; the tilt model in `planar_fit_detection.py`, the
time-lag model in `timelag_detection.py`; `tests/test_changes.py`,
`tests/test_changes_command.py`, `tests/test_changes_timelag.py`). Two models.
The statistics and their evidence are argued in [`planar-fit.md`](planar-fit.md)
D11–D14, where they were first built; this note holds what is general.

## The method in one paragraph

Every assessment fits one model per period and presumes the periods are
known. `assess changes` finds, from the reduction's slot means alone, the days
on which a quantity's fit changed: an exact partition over local-standard days
under a BIC that counts effective slots, robust to weeks of spurious slots,
with physical criteria on every boundary (apart against its own noise; a step,
not a ramp; whatever the model adds), and a wander diagnostic for the periods
in which nothing stands out from the quantity's own drifting. It writes what
it found, with the evidence, and applies nothing.

## Decisions

### D1. One verb, one file, a section per quantity

`fluxit assess changes` is the fourth assessment type, beside
`spectral-attenuations`, `planar-fit` and `timelag`, and writes
the station's `<store>/ec/assessment/<seconds>/<name>/changes_assessment.json`
at the project's averaging period (DESIGN.md D23, since fluxit-124): a version, the shared
settings (`assess.changes.*`), the breaks already confirmed, and a section per
quantity holding the spans searched and, per span, the proposals, the
refusals, the periods with their drift and wander, and the daily series a
panel draws them over. What is proposed is a *question about the record*, so
it is a command of its own and not a setting of the fit it might inform; a
panel that shows "what changed at this station" reads one file.

*Rejected:* a setting of each consuming assessment (`detect_periods =
propose`, as first built): the proposals then live in the planes file, are
overwritten whenever the fit's settings change, and force the planes to
refit whenever the search's settings do. *Rejected:* one command per
quantity (`assess tilt-changes`, …): two verbs for one question once the
second model exists.

### D2. A model is four things

`ChangeModel`: the design matrix from the regressors; a separation in
response units expressed in the quantity's own unit (a pitch in degrees, a
lag in seconds); the coefficient groups a change may move alone, for the
verdict; and any physical test of its own. Everything else — the partition,
the screening, the inflation, the noise of a separation, step against ramp,
drift, wander, the evidence — is the core's, and the same for every model.
The tilt is the first (`TiltModel`: `w ~ 1, u, v`; the direction-by-direction
test; the verdict *offset* | *tilt* | *both*); the time lag is the second (D6).

*Rejected:* a model interface wide enough for everything imaginable before a
second model exists. Four methods; the time-lag model will bend them, and
that is cheaper than two implementations under two names.

### D3. The search is confined to what is already known

The record is cut at the timeline's splits and at the breaks already
confirmed, and each span is searched alone: a known change needs no finding
and, found first, would mask the others. So a confirmed proposal disappears
from the next search's proposals, which is how the user sees that it took.

### D4. Confirmation is the consumer's setting, never the engine's act

A proposal is applied by the user writing its date into the setting of the
assessment that fits per period: `planar_fit.period_breaks` for the tilt.
That assessment refits on its own because its settings changed. Nothing in
the store is touched, no metadata is edited, and `run` never runs
`assess changes` unasked: a question the user did not ask should not run
on every processing. The reasoning, and the rejected alternatives, are
[`planar-fit.md`](planar-fit.md) D10.

### D5. What is flagged travels with the fit, what is proposed with the search

A period whose blocks wander is a fact about the fit that was applied, so
the planar-fit assessment computes and writes it for every period, whether
or not `assess changes` was run; the search reports it too, for the spans it
searched. A proposal is a fact about the record and lives only in the
changes file.

### D6. The time-lag model: a floor of one sampling step, humidity as a quadratic, and a class-by-class test

`timelag_detection.LagModel`, per gas column of the reduction summary, on
the slots whose covariance peak was found: `lag ~ 1`, or `lag ~ 1 + h + h²`
(`h` = RH/100) for a sorbing gas on a closed path. A separation is the RMS
of the two fits over the observed humidity, in seconds. Two things the
tilt never met: the lag is quantised at the sampling interval, and at a
good closed path more than half the slots sit on one value, so the model
carries a noise floor of one step (`sigma_floor`) for the screening, and
the same floor as the least change it will call one (`min_size`): a shift
of a fifth of a step is real statistically and nothing the flux
computation could apply. The verdict tells *level* (every RH class shifted:
a tube shortened, a flow changed) from *humidity* (the line sorbs more or
less), and the model's own test asks that the change hold humidity class
by class, because the dependence is convex and a season of other
humidities moves the whole-record quadratic where the lag did not move.
A period whose fortnights stray more than 0.3 s, the assessment's minimum
window half-width, has no stable lag: a smaller wander is found again by
the covariance search at process time, a larger one is not.

On twenty stations (`../evidence/2026-09-22-timelag-changes.md`):
CO₂ lags stable to a sample everywhere, one proposal (the end of two
winter weeks of spurious peaks at FI-Sod), one missed (BE-Vie's two-month
excursion of three samples, which dominates a very stable record and
inflates the noise it is tested against); H₂O one clear change (FI-Hyy,
31 March, 2.3 s, the line stopped sorbing) and fourteen records with no
stable lag over nine months.

*Rejected:* the assessment's RH classes as dummy columns (a class absent
on one side is unconstrained, and the separation over it is noise); a
linear dependence on humidity (the dependence is convex, and a season of
humid air became a change). *Rejected the same day:* estimating the
inflation under each candidate partition, which would have found BE-Vie's
step: it turned every station's wandering into steps, dozens of refusals
per record, twenty times slower.

## The next models

| Quantity | Model per period | A step means | Consumer |
|---|---|---|---|
| cut-off frequency | `fc ~ f(RH)` | a tube replaced or contaminated | `assess spectral-attenuations`, per period |
| north offset | `WD_sonic − WD_biomet ~ 1` | the sonic turned on the boom | a metadata proposal: this one is instrument history |

Each model earns its place the way the tilt and the lag did, on a record
where one fit visibly failed.
