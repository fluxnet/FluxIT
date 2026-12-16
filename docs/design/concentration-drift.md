# Concentration drift: correcting fluxes for biases in gas concentration

> **Status — implemented, 2026-09-12; reduced to two methods 2026-09-13.**
> `raw.correct_concentration_drift`, `offset` or `fratini14` (the linearised
> gain; `fratini14_gain` is its old name and still accepted), off by default. The optics are `src/fluxit/calibration.py`,
> the bias model `src/fluxit/drift.py`, the driver
> `src/fluxit/steps/raw/correct_concentration_drift.py`. Tests:
> `tests/test_concentration_drift.py`, `tests/test_ghg_calibration_scrape.py`.
>
> Since 2026-10-07 the reduction applies the correction's mean shift under
> the same anchors (§5.1, DESIGN.md D3); `process` applies the project's
> method as before.
>
> Two things remain open and are marked **OPEN** in the text below: whether
> the instrument's own zero/span values can supply the anchors without
> operator input, and where a downloaded reference series should come from.

Reference: Fratini, G., McDermitt, D. K. and Papale, D. (2014). *Eddy-covariance
flux errors due to biases in gas concentration measurements: origins,
quantification and correction.* Biogeosciences 11, 1037–1051.
doi:10.5194/bg-11-1037-2014.

A worked explainer of the gain form, with figures computed from the engine, is
`../teaching/concentration-drift-gain.html`.

---

## 1. Why a bias in the mean is not harmless

The received wisdom is that a slowly varying bias in gas concentration cannot
affect a covariance, because the covariance is computed about the mean and the
bias cancels. That is true only if the instrument is linear.

It is not. An NDIR analyser measures **absorptance** `a` — the fraction of
infrared power the gas removes over the path — and converts it to a
concentration through a calibration curve `ρ = F(a)` that is strongly
curvilinear, because broadband absorption is the sum of many partly saturated,
partly overlapping spectral lines. Contamination, ageing or a bad calibration
shift the absorptance by an offset `a₀`. That does two things:

1. it moves the reported mean concentration, which everyone expects; and
2. it moves the **operating point along a curved function**, so the local
   slope `dρ/da` changes. The same turbulent fluctuation in `a` now maps to a
   *different* fluctuation in `ρ`.

The second is the flux error, and it is not small. Measured on the real
LI-7200 curve of unit 72H-0638 (see §4), the fractional flux error runs
**0.28 to 0.35 times the fractional concentration error** — reproducing the
paper's "about 30–40 %".

| baseline CO₂ | bias | fractional conc. error | fractional flux error | ratio |
|---|---|---|---|---|
| 400 µmol/mol | 5 µmol/mol | 1.25 % | 0.38 % | 0.31 |
| 400 µmol/mol | 20 µmol/mol | 5.00 % | 1.52 % | 0.31 |
| 400 µmol/mol | 70 µmol/mol | 17.50 % | 5.23 % | 0.30 |
| 600 µmol/mol | 20 µmol/mol | 3.33 % | 1.16 % | 0.35 |
| 13 mmol/mol H₂O | 2 mmol/mol | 15.38 % | 4.66 % | 0.30 |
| 5 mmol/mol H₂O | 2 mmol/mol | 40.00 % | 8.96 % | 0.22 |

A 70 µmol/mol drift — the paper's own field experiment reached exactly that in
45 unmaintained days at a dusty agricultural site — is a 5 % error in F_c that
looks like nothing in the data.

## 2. The algebra

Writing `z` for the instrument's adjustable zero parameter and `z₀` for its
correct value, the paper's Eqs. (7)–(11) give

```
a₀ = 1 − z/z₀                        (8)   the offset, by definition
aₘ = a₀ + (1 − a₀) a                 (9)   what the instrument reports
a  = (aₘ − a₀) / (1 − a₀)           (10)   the correction
Δaₘ = (1 − a₀) Δa                   (11)   fluctuations are rescaled
```

Eq. (10), with `ρ = F(a)` in both directions, is the whole correction. Since
2026-09-13 FluxIT applies it as what it collapses to (§2.1): the corrected
mean and one scalar gain per gas per slot — the method `fratini14`. The
sample-by-sample form survives only in the tests, as the reference the gain
is checked against
(`../evidence/2026-09-13-drift-gain-only.md`).

### 2.1 It collapses to a mean shift and one scalar gain

Two different spans of the curve are in play, and only one of them is
approximated. The **bias** moves the operating point a long way — at
400 µmol/mol a 70 µmol/mol bias shifts the absorptance by 13 % of its value —
and across that span the curve is evaluated exactly, because its curvature
there is the entire subject. The **turbulence** moves it a short way: ±2
µmol/mol is 0.8 % of the absorptance, seventeen times less. Across that second
span, and only that one, `F` is taken as straight. Differentiating the
composition `ρ → a → a_corrected → ρ_corrected`:

```
ρ_corr = ρ̄_true + g · (ρ_meas − ρ̄_meas),
g = F′(a_true) / [ F′(a_meas) · (1 − a₀) ]
```

The identity `corrected flux = g × uncorrected flux` is **exact by
construction**, to 10⁻¹⁵, because the gain is applied in the column's own
reported quantity — see §4.1, where getting that wrong cost 1.7 %.

How close the gain method is to the full sample-wise inversion is a separate
question, and the answer depends on the water.

| case | `g` | difference in the resulting covariance |
|---|---|---|
| CO₂ 2 µmol/mol bias, **water steady** | 0.998488 | 1.8 × 10⁻⁹ |
| CO₂ 10 µmol/mol, water steady | 0.992422 | 5.9 × 10⁻⁸ |
| CO₂ 70 µmol/mol, water steady | 0.950274 | 4.1 × 10⁻⁷ |
| CO₂ 70 µmol/mol, **water fluctuating**, molar density | 0.947916 | 1.7 × 10⁻³ |
| CO₂ 70 µmol/mol, **water fluctuating**, dry mixing ratio | 0.947916 | 1.5 × 10⁻² |
| real DE-Sor slots, closed-path mixing ratio | — | 3.6 × 10⁻³ |

The first three rows are what a fixture with constant water reports, and
quoting them alone oversells the linearisation. Two things open the gap once
water moves:

1. **Equivalent pressure.** `Pe = P(1 + (ψ_w − 1)χ_w)` is per-sample in the
   full inversion and a slot mean in the gain. Water broadens the CO₂ band, so
   a water fluctuation correlated with `w` is a small absorptance fluctuation
   correlated with `w`.
2. **The reported quantity.** A dry mixing ratio is a nonlinear function of the
   corrected density, so correcting the density is genuinely *not* a pure gain
   on the mixing ratio's covariance. For a molar density the second effect is
   absent, which is why that row is an order of magnitude smaller.

Which of the two answers is better is not obvious, and depends on something
outside the algorithm: the full inversion is exact **only if the per-sample
state it reconstructs the absorptance from is the analyser's real cell state.**
Where that state is missing and ambient is standing in for it — DE-Sor, and
most sites older than the LI-7200 — its extra terms are reconstruction noise,
not signal, and the gain's slot-mean treatment is arguably the more honest one.

### 2.1.1 The curvature is not a correction to the answer, it is the answer

`g` factorises into two parts that do different jobs and point opposite ways:

```
g = [ F′(a_true) / F′(a_meas) ]  ×  [ 1 / (1 − a₀) ]
      the curvature term            the Eq. (11) term
```

The second is what you get if `F` is a straight line: fluctuations were scaled
by `(1 − a₀)`, so scale them back. The first exists only because `F` is curved.
On the real LI-7200 curve at 400 µmol/mol:

| bias | 1/(1 − a₀) | F′(a_true)/F′(a_meas) | `g` |
|---|---|---|---|
| 2 µmol/mol | 1.000535 | 0.997938 | 0.998472 |
| 10 µmol/mol | 1.002669 | 0.989785 | 0.992427 |
| 70 µmol/mol | 1.018420 | 0.933108 | 0.950296 |

At 70 µmol/mol the linear-instrument term says the flux is 1.8 % too *low*; the
truth is that it is 5.0 % too *high*. The curvature term is larger, and it has
the opposite sign. An implementation that dropped it would not be slightly off
— it would be wrong in direction.

Note the direction throughout: a **positive** bias inflates the measured
fluctuations, so the correction *shrinks* them and `g < 1`.

**Why this matters architecturally.** `g` is one number per gas per slot, and
the corrected flux is the uncorrected flux times `g`. So the correction need
not be applied to raw data at all — it can be applied to a **cached** covariance.

To be precise about which stored thing, because the two are not
interchangeable: this means the **reuse cache**, whose per-slot statistics are
computed downstream of the user's own `[raw]` pipeline. It does **not** mean the
store's reduction. Those covariances come from a hardcoded, version-pinned
recipe that is deliberately independent of user choices — no user despiking, no
user tilt, no user time lag — because their job is to give `assess` a canonical
view of the data. They are not fluxes and must never be used as fluxes.

Anchors are the input that arrives late and gets revised: a calibration check
months after the data, a remembered cleaning, a better reference series. With
`fratini14` none of that need mean reprocessing the archive. FluxIT applies
it to the raw signal today, for a single code path; the cache-side application
is noted in `NEXT.md`.

That is also a principled version of the paper's own fallback: §4 suggests
that where raw data are gone, one can "establish error curves … and use that to
derive correction factors to apply to each flux value". The gain *is* that
factor, computed from the actual operating point rather than read off a chart.

### 2.2 Where FluxIT departs from EddyPro

EddyPro implements this (`src_rp/drift_correction.f90`,
`drift_retrieve_calibration_events.f90`), and FluxIT differs in two places on
purpose.

**The offset.** EddyPro forms `a₀ = aₘ − a`, a plain difference of the biased
and unbiased absorptances. That holds `z/z₀ = 1`. But Eq. (8) says
`z/z₀ = 1 − a₀`, and the correction that *consumes* the offset (Eqs. 10–11)
uses exactly that. Inverting Eq. (9) properly gives

```
a₀ = (aₘ − a) / (1 − a)
```

which is larger by `a/(1−a)` — about **14 % of `a₀`** at ambient CO₂, where
`a ≈ 0.12`. FluxIT uses the exact form; `offset_form = eddypro` selects the
other for parity work.

**The mean.** EddyPro applies `ā → ām − a₀` and `a′ → a′/(1 − a₀)`. The second
is right; the first drops the `1/(1 − a₀)` that Eq. (10) puts on the mean too.
FluxIT applies Eq. (10) to the whole signal, mean included.

Neither difference is large, and neither is a bug in the physics — they are
first-order simplifications. They are called out because they are the kind of
thing that is invisible in a comparison unless someone says where to look.

## 3. The two halves, kept apart

The thing that makes the EddyPro implementation awkward to use is that the
optics and the drift model are fused: the correction, the interpolation and the
file format are one subroutine, so a new drift model means editing the
correction. FluxIT splits them.

```
calibration.py   the OPTICS: ρ = F(a), F⁻¹, F′, and Pe. Knows nothing about
                 time, drift or anchors.
drift.py         the BIAS MODEL: anchors, and what is assumed between them.
                 Knows nothing about raw data or the pipeline.
steps/raw/correct_concentration_drift.py   joins them to the data.
```

### 3.1 The curve

`ρ/Pe = A x + B x² + … , x = a/Pe`, a polynomial through the origin, with `Pe`
the **equivalent pressure** — water broadens absorption lines more than dry air
does:

```
Pe = P (1 + (ψ_w − 1) χ_w)
```

`ψ_w` is a per-model foreign-gas broadening coefficient, 1.1–1.6 across models.
It is the `(Band (A …))` entry of the instrument's own config, and it is 1.15
on the LI-7200 — which is exactly the `0.15` EddyPro hard-codes. FluxIT reads
it rather than assuming it. The water band is not broadened by water, so H₂O
curves take `Pe = P`.

Inversion is vectorised Newton from the linear-term guess; it round-trips to
machine precision (0.0 to 2 × 10⁻¹³ mmol m⁻³ on densities of order 1000). Two
guards matter:

* **monotonicity is checked at construction, not assumed.** The LI-7200 CO₂
  curve's fifth-order term is negative and the fit does turn over; a curve that
  stops increasing inside the range it must cover is refused with a message
  saying the coefficients or their units are wrong.
* **a density the curve cannot reach returns NaN**, not the domain edge. A
  silently saturated slot is worse than a missing one.

### 3.2 Anchors — where the truth is known

An anchor says: *at time t the analyser read X while the truth was Y.* The
user's question was where those come from, and there are four answers of
increasing convenience.

1. **A calibration-check file** — a CSV, one row per gas per check, with
   explicit units (the reader refuses a row without them: guessing from
   magnitude is how a 400 becomes 400 mol/mol). `cleaning = 1` says the optics
   were cleaned straight after, so the bias returns to zero and starts
   accumulating again. That is what makes the paper's sawtooth representable;
   without it a cleaned instrument is modelled as drifting smoothly through
   the cleaning.

2. **A continuous reference series** — a parallel stable analyser, a profile
   system, a model, a background record. Any column FluxIT already has, EC or
   biomet. **This must be low-passed before it is believed**, and that is not a
   refinement, it is the point: a drift is slow (days to months) and an
   ecosystem is not (hours). An offset followed at slot resolution would
   subtract the diurnal CO₂ cycle as if it were dirt on a window.
   `smooth_days` (default 7) is where that line is drawn, and it is where the
   distinction between a co-located analyser (short window defensible) and a
   background record from a database (it is not) gets stated.

3. **The instrument's own dated record.** LI-COR analysers stamp every zero and
   span with a date inside `system_config/co2app.conf`, which travels inside
   every `.ghg` archive and which EddyPro has never read.
   `build_metadata_timeline --from-ghg` now harvests it:
   `[calibration.<handle>]` is written into the base INI automatically — the
   coefficients, the serial number and the band coefficient, with nothing
   typed — and every change of a dated calibration entry is reported as an
   event and drafted into an anchor file with the concentrations left blank.
   Verified on 1310 real archives.

4. **OPEN — the instrument's own zero and span *values*.** The same config
   carries `(ZeroCO2 (Val 1.1062))`. If that `Val` is the `z` of Eq. (7), then
   the drift accumulated between two calibrations is
   `a₀ = 1 − z_before/z_after` — and the anchors need **no operator input at
   all**, for any LI-COR site with archived `.ghg`. The identification is an
   inference from the paper's Eqs. (7)–(8) plus the fact that the value sits
   near unity; it is not documented anywhere I can check, so it is not
   implemented. If it holds it is the single biggest usability win available
   here, and it needs one person who knows the firmware to confirm or deny it.

### 3.3 What happened between anchors

Not knowable, only assumable — so the assumption is named in the analyser's
metadata (`drift_model`, fluxit-121) rather than built in.

| model | assumption |
|---|---|
| `linear` | contamination accumulates at a constant rate (the paper's original) |
| `step` | the bias appears at the check and is held |
| `nearest` | each slot takes the closer anchor; deliberately crude and honest about it |
| `proxy` | interpolate on a contamination proxy rather than on time |
| `continuous` | a reference series exists throughout; read it, after smoothing |

`step` deserves a word. The paper's own field data argue for it: the observed
deviations "occurred mostly as a relatively small number of sudden changes …
rather than in a continuous fashion", which the paper names as the main limit
on its correction's accuracy. Where deposition is episodic, `linear` is the
wrong model and `step` is the right one, and FluxIT should not force the
choice.

`proxy` is EddyPro's `signal_strength` generalised. EddyPro scales the drift by
the analyser's reference counts between two calibrations, with an LI-7200
temperature compensation, and only for CO₂ and H₂O. Here the proxy is any
declared column — signal strength, AGC, RSSI, reference counts — for any gas.
The user's note that this worked "with mixed success" is reflected in two
choices: it is not the default, and a proxy that wanders outside its own
endpoints is **clamped rather than extrapolated**, because a proxy is a noisy
stand-in for contamination, not a clock.

Every model returns NaN where it has nothing to say, and NaN means *this slot
is not corrected*, never a silent zero. Extrapolation beyond the anchored span
is bounded (`max_extrapolation_days`, default 30) and can be switched off.

## 4. The three methods

| method | needs | corrects the mean | corrects the flux |
|---|---|---|---|
| `offset` | anchors only | yes | **no** |
| `fratini14` | anchors + curve | yes | yes |

`fratini14` is the correction, with the curve evaluated exactly across the
bias and linearised only across the turbulent fluctuations — §2.1.
`fratini14_gain`, its name for one day, is accepted as an alias.

**The sample-by-sample form of Eq. (10) was implemented and dropped
(2026-09-13),** on the author's call and with the measurements in
`evidence/2026-09-13-drift-gain-only.md`.
Three reasons. It is the exact inversion **only if** the per-sample state it
reconstructs each absorptance from is the analyser's real cell state; where
ambient stands in for a cell — DE-Sor, and every site older than the LI-7200 —
its extra terms over the gain are reconstruction noise rather than signal, and
it looks authoritative while being so. It was the only thing in the module that
needed `n_air`, `χ_w`, `Pe` and `ρ` per sample, so dropping it made the whole
state path scalar. And that per-sample reconstruction was the mechanism behind
both bugs found the same day — `offset` moving the flux by 0.7 %, and the gain
identity failing by 1.7 % — each a division by the per-sample `n_air(1−χ_w)`
injecting water-correlated structure into a column.

It survives as `_samplewise_reference()` in the test file, the arrangement this
repo already uses for `_fit_ar_py` and the `_*_pass_py` despiker originals: the
gain's correctness claim is that it equals the exact inversion, and that has to
stay runnable rather than being a number in a document. Measured against it,
water constant, the gain agrees to 3.4 × 10⁻⁶ on the covariance and recovers a
known signal to 2.0 × 10⁻⁶ on the worst sample.

### Why `offset` cannot correct the flux

Because a covariance is taken about the mean, and `offset` only moves the mean.
The anchor gives one number per gas per slot, so the operation is a constant
subtraction and

$$\operatorname{cov}(w,\; c - \Delta) = \operatorname{cov}(w, c)
 - \operatorname{cov}(w, \Delta) = \operatorname{cov}(w, c)$$

exactly. Measured end to end on DE-Sor: FC identical to 4 × 10⁻¹³.

That identity is the received wisdom the paper overturns — and it is *correct*
arithmetic. What is wrong is the premise it is usually applied under. For a
linear instrument a concentration bias really is harmless, because the only
thing it does is shift the mean. For a curvilinear one the same absorptance
offset does two independent things: it shifts the mean **and** it rescales
every fluctuation by $1/(1-a_0)$ while moving the operating point to a part of
the curve with a different slope. The flux error lives entirely in the second,
and `offset` does not address it.

The reason it *cannot* is where in the chain it acts. By the time a
concentration exists, the signal has already been through $F$ and the
fluctuations are already mis-scaled; the damage is not in the mean, so no
operation on the mean reaches it. Undoing it means going back up to
absorptance, applying Eq. (10) and coming back down — which is exactly the
step that needs the calibration curve, and exactly what `offset` does without.

**Where it does move the reported flux.** The raw covariance is untouched, but
the mean concentration is an input further downstream: it appears in both WPL
terms — $(\bar{c}/\bar{\rho}_d)\,\mu E$ and $(\bar{c}/T)(H/\rho c_p)$ — and
in the single-point storage term. So for a gas that needs WPL (open path, or a
density), `offset` does change the reported flux, through the mean and not
through the covariance. For a closed-path mixing ratio, which needs no WPL, it
changes nothing at all: that is the DE-Sor case above.

**One implementation consequence**, worth stating because it was a bug
(2026-09-13). The shift must be a genuine constant *in the column's own
reported quantity*. Applying it by converting to density, subtracting, and
converting back divides a mixing ratio by the per-sample $(1-\chi_w)$, so the
amount subtracted tracks water — and water correlates with $w$. That put a
0.7 % spurious change into the flux from the one method whose entire claim is
that it makes none. It is now one number per gas per slot, and
`test_offset_does_not_touch_the_covariance_in_any_form` holds all three
measurement forms to it with fluctuating water.

`offset` exists because it is what can be done when the vendor curve is
unavailable, and because it is honest about stopping there. It must not be
mistaken for the correction.

## 5. Where it runs, and why there

Second in the raw pipeline, between `meas_statistics` and
`convert_gas_mf_to_mr`:

* **after `meas_statistics`**, so the as-measured statistics stay as measured;
* **before `convert_gas_mf_to_mr`**, because the correction is defined on what
  the analyser actually reported, and because that conversion uses the
  analyser's own H₂O, which should itself be corrected first;
* **before `filter_physical_thresholds`**, because a drifted analyser reads
  outside the plausible range — that is what drift *means* — and screening
  first would delete the very slots the correction exists for. EddyPro places
  it after both despiking and QC, which has this hazard.

H₂O is corrected before the other gases on the same analyser, because the
corrected water is what enters their equivalent pressure.

The absorption happens in the optical cell, so a closed-path analyser uses its
own `T_CELL` / `PRESS_CELL`; an open path uses ambient. Falling back from cell
to ambient on a closed path changes the correction, so it warns rather than
doing it quietly.

### 5.1 In the reduction: the mean shift only (2026-10-07)

`fluxit reduce` runs the step too, in the same position and for the same
reason, but applies only the mean shift — the `offset` method, whatever
method the project selected, and nothing when the project has the correction
off. The reduction's products are not fluxes, so the gain is not its
concern; what it needs corrected are the means, for two consumers: the
species plausibility screen, which must not reject a slot because the
analyser was dirty, and the H₂O mean that sorts slots into the RH classes of
the water-vapour cut-off model. The lags and the normalised spectra the
assessments fit are invariant to the gain the reduction does not apply.

What determines `a₀(t)` — the anchor file and `drift_model`,
`drift_offset_form`, `drift_extrapolate`, `drift_max_extrapolation_days`,
`drift_proxy` — is station metadata, in each analyser's
`[calibration.<handle>]` beside its curve (fluxit-121; until then it was a
set of project keys that crossed into the reduction's closed recipe). Both
phases read it from the slot's resolved metadata, because the reduction must
use the same `a₀(t)` as `process` or the two disagree about what the data
is, and a reduction no longer depends on a pipeline for it. The settings are
in the slot's metadata and so in its fingerprint; while drift is on, the
content of every anchor file the store's timeline names is added to every
slot's fingerprint (`drift_anchor_signature`), so a revised anchor file
re-reduces the store — a bounded cost, as for biomet: anchors change rarely. While it is
off, nothing is added, and a store reduced without drift keeps its
fingerprints. `process` is unchanged: it applies the project's method,
`offset` or `fratini14`, to the samples. The split is in the pipeline
sequence itself (`steps/raw/pipeline.py`, the step's `reduction_method`),
so the exception is visible where the steps are listed rather than buried in
the recipe dictionary. Tests: `tests/test_reduction_recipe.py`, the drift
section.

## 6. How it was verified

Not by comparison against EddyPro — that would test agreement, not
correctness. By **round trip**: a clean synthetic signal is pushed through the
paper's own instrument model (Eq. 9) to manufacture a biased measurement, and
the correction is asked to recover the original.

* Recovery is exact to 10⁻¹⁰ relative, in all three measurement forms
  (MD, MF, MR).
* The covariance returns to the true one to 10⁻⁹, from 3–8 % wrong.
* The reported gain, times the biased covariance, equals the corrected
  covariance to 10⁻¹².
* The flux/concentration error ratio lands at 0.28–0.35, reproducing the
  paper's headline from an independent implementation.
* The curve's absorptance at 400 µmol/mol is 0.122, in the physical band — a
  units error of 1000× would show up here and nowhere else, since the round
  trip is self-consistent whatever the units are.

## 7. Open questions

The open questions of this subsystem are kept in
`../NEXT.md`, "Concentration-drift correction", and are not
repeated here: the zero/span identification of §3.2.4, a downloaded reference
series (fluxharbor's to fetch; `drift.py`'s reference-series path is the
hook), applying the gain from the reuse cache (§2.1.1 — the cache, not the
store's reduction), analysers other than LI-COR, which interpolation model is
right at a given site, and the field validation that has not been made.
