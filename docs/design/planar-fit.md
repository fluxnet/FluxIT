# Planar-fit tilt correction — design decisions

Status: **implemented 2026-09-10** (`steps/flux/planar_fit_assessment.py`,
`steps/flux/planar_fit_io.py`, `steps/raw/correct_anemometer_tilt.py`,
`fluxit assess planar-fit`). Verified against synthetic geometry
(`tests/test_planar_fit.py`) and through the store
(`tests/test_planar_fit_e2e.py`). **Not yet verified against an EddyPro
planar-fit run** — no e2e reference with `rot_meth = 3` exists locally.

**Detection added 2026-09-22** (D10–D16): days on which the plane changed are
*proposed* with their evidence by `fluxit assess changes` (`steps/flux/changes.py`,
the tilt model in `planar_fit_detection.py`), confirmed by the user in
`period_breaks` (D10, decided); sector boundaries can be given or detected; a
plane that wanders is flagged in the planes file itself. Evidence on twenty
stations: `../evidence/2026-09-22-planar-fit-detection.md`.

Sources: Wilczak, Oncley & Stage (2001), *Sonic anemometer tilt correction
algorithms*, Boundary-Layer Meteorol. 99:127–150; van Dijk, Moene & de
Bruin (2004), *The principles of surface flux physics: theory, practice and
description of the ECPACK library*, Wageningen, §3.6.4; EddyPro 7 help,
*Axis rotation for tilt correction* and *Planar fit configuration dialog*.

## The method in one paragraph

Over a collection of slots the slot-mean wind vectors, measured in the
sonic's frame, lie on a plane: `w = b0 + b1·u + b2·v` (Wilczak eq. 39).
The plane's unit normal is the true vertical; two angles rotate the sonic
frame onto it, once for every slot of the collection. A third, per-slot
rotation about the new vertical aligns `u` with the slot's mean wind, as
the double rotation does. Against the double rotation this spends the
sampling error of the mean `w` once instead of per slot, and it can
represent a non-zero lateral stress. van Dijk's variant fixes `b0 = 0`
(the plane through the origin) because `b0` is an extrapolation of the
plane to `u = v = 0`, far from any data, and they found it unreliable as a
`w` bias estimate.

## Decisions

### D1. It is an assessment, parallel to the spectral one

The planes are a **store product**: `fluxit assess planar-fit` fits them
from the reduction and writes the station's
`<store>/ec/assessment/<seconds>/<name>/planar_fit_assessment.json` (several
named fits per averaging period; a pipeline names the one it uses, else
`default`: DESIGN.md D23, fluxit-124);
`fluxit process` reads that file. `fluxit run` chains it, and `process`
runs the assessment itself when the tilt method needs it and the file is
missing — exactly the in_situ pattern.

*Rejected:* fitting at process time from the slots being processed. It
would couple the plane to the processing window (a January slot and a
July slot of the same site would get different planes), re-fit on every
invocation, and be impossible to inspect on its own.

### D2. The slot means come from the reduction, before any rotation

The reduction summary now carries `wind_u_unrot`, `wind_v_unrot`,
`wind_w_unrot`: the slot-mean wind vector in the sonic frame after
`adjust_anemometer_coordinates` and before `correct_anemometer_tilt`,
taken from the same `compute_wind_direction` call that gives `WD`. That is
the frame the tilt step sees at process time, so the plane applies there
without any re-derivation. `REDUCTION_RECIPE_VERSION` went 3 → 4, so
existing stores re-reduce.

*Rejected:* re-reading raw slots at assess time (the reduction exists so
that assess never touches the store's data); storing post-rotation means
(after a double rotation mean `v` and `w` are zero by construction —
there would be nothing to fit).

### D3. One namespace for the knobs, read by both sides

All settings live under `raw.correct_anemometer_tilt.planar_fit.*` and
are read by the assessment and by the tilt step. `planar_fit_no_bias` as
the method name forces `intercept = false` whatever the knob says, and
the tilt step refuses an assessment fitted with the other setting.

*Rejected:* a separate `assess.planar_fit.*` namespace. Two places to
keep in sync, and the no-bias mismatch becomes a silent error class.

### D4. Periods split where the sonic's metadata changes

By default (`periods = timeline`) the record is cut at every timeline
transition of an `instrument.<sonic>.*` key — a moved, re-levelled or
swapped sonic is a new plane. A rolling window (`window_days`,
`step_days`) can bound the collection further; a window never straddles
a cut. `periods = whole` reproduces EddyPro's single collection.

*Rejected:* whole-record only (van Dijk's warning that setup drift makes
a long collection lie; a sonic swap mid-record is common); fixed monthly
periods (arbitrary, and blind to the actual change dates the timeline
already knows).

### D5. Sectors, and what happens when one is empty

Equal-width sectors clockwise from north plus `sector_offset_deg`, with
`exclude_sectors` for obstructed directions, as EddyPro. The north is the
project's `sector_frame` (DESIGN.md D16): `magnetic` by default since
2026-11-09, as for every user angle -- the assessment places a slot by the
summary's `WD` less the declination, the tilt step by `WD_MAG` -- or
`geographic`, for angles read off a map, both by `WD`, as EddyPro and FluxIT
before 2026-11-09 did. A slot whose
sector has no resolved plane uses, per `fallback`: `neighbour` (default)
the angularly closest resolved sector of the same period, then the double
rotation if the period has none; `double`; or `none` (left unrotated).
The choice is recorded per slot as `ROTATION_PLANAR_FIT_FALLBACK`
(0 own sector, 1 neighbour, 2 double rotation, 3 unrotated), a
number so it survives the result wrapping and the CSV.

*Rejected:* failing the slot (a thin sector is normal early in a record);
silently applying no rotation.

### D6. Ordinary least squares on `w`, as in both sources

`fit_plane` solves Wilczak's normal equations (van Dijk eq. 3.40 / 3.46)
via `lstsq`. Slot selection follows EddyPro: minimum horizontal speed,
maximum |mean `w`|, minimum slots per sector. One optional pass of residual
outlier rejection (`outlier_sigma`) is fluxit's own, off by default.

*Rejected:* orthogonal (total) least squares — the eigenvector of the
slot-mean covariance with the smallest eigenvalue. Geometrically cleaner,
but it is not what EddyPro or ECPack compute, so it would forfeit parity
for a difference that is negligible when the horizontal spread dwarfs
`w`'s (it always does). Kept as a note, not a knob.

### D7. What the output reports

`ROT_PITCH` = β (rotation about the new y axis), `ROT_ROLL` = α (about
the sonic x axis), `ROT_YAW` = the per-slot third rotation in the double
rotation's convention, so the column means the same thing whichever
method ran. Also `ROTATION_PLANAR_FIT_W_OFFSET` (= `b0`), `_SECTOR`
(1-based) and `_FALLBACK`. `ROT_ROLL` is no longer forced to 0. The
per-slot residual and its yardstick (`_W_RESIDUAL`, `_RMSE`) are D9.

### D8. ep2fluxit translates, it does not import EddyPro's planes

`rot_meth = 3/4` → `planar_fit` / `planar_fit_no_bias` with
`periods = whole` and EddyPro's window, thresholds, north offset and
equal-width sectors carried over. FluxIT fits its own planes from its
own reduction; EddyPro's planar-fit file is not read. Unequal sector
widths are a caveat, not an approximation.

### D9. The mean w a plane leaves is reported, and nothing is built on it

A plane zeroes the mean `w` of its collection, not of the slot, so every
slot keeps a residual. The tilt step records it when a plane was applied
(own sector or neighbour): `ROTATION_PLANAR_FIT_W_RESIDUAL`, the slot's
mean `w` in the plane's frame, and `ROTATION_PLANAR_FIT_RMSE`, the scatter
of the collection's slot means about that same plane — the yardstick the
residual is read against. After the double-rotation fallback there is no
residual and after `none` there is no plane, so both stay empty. It is a
diagnostic of the fit: it enters no flux and sets no flag. What it is made
of, the mathematics, and how to read it are in
`../teaching/planar-fit-residual-w.md` (2026-09-21).

*Rejected:*

- **A `w_mean · c_mean` "vertical advection" column.** It is not a term of
  the scalar budget. Continuity makes the air that a mean `w` brings through
  the top of the layer leave through its sides at the column's
  concentration, so the term is `w_r (c_r − <c>)` (Lee 1998) and the bare
  product is larger by `c_r / (c_r − <c>)`: 20 times for a 20 ppm
  difference between the top and the column, 400 times for 1 ppm. In the
  density formulation a
  `w_mean · rho_c` term does exist, with `w_mean` set by the dry-air
  constraint — that is the WPL term, already in the flux, and its
  mass-weighted counterpart is already reported as `W_STEFAN` /
  `<FLUX>_NDIFF`. A sonic-derived version would count it twice under
  twenty times its size in noise.
- **Lee's term itself, computed by the engine.** It needs the column mean
  of the scalar and the engine has single-point storage only. With a
  profile it would still be one half of the advection: Finnigan (1999) and
  the ADVEX campaigns found the horizontal half of similar size and often
  opposite sign. If it is ever wanted it is a downstream analysis of the
  output file, which these two columns make possible.
- **Relying on the generic `W` column.** It carries the same number
  whenever a plane was applied, but what it means changes with the method
  and with the fallback a given slot took, and the yardstick existed only
  in the store's assessment file, which downstream packages do not read.
- **A quality flag on the standardised residual.** No threshold has
  support for eddy covariance, and the residual judges the plane over a
  collection far better than it judges one slot.

### D10. A change the metadata does not know is proposed by `assess changes`, confirmed by the user in a processing setting, and applied by nothing else

Decided 2026-09-22 (owner). Two things are kept apart:

- **What the station log knows is metadata.** A sonic swapped, moved or
  re-levelled by a technician enters the metadata timeline before onboarding,
  and the planar fit cuts its periods there (D4), as before.
- **What the data show is a processing choice.** `fluxit assess changes`
  ([`changes.md`](changes.md)) searches the record inside the periods already
  known and writes the days it proposes, with the evidence, into
  `changes_assessment.json`. It applies nothing. The user confirms a day by
  putting it into **`planar_fit.period_breaks`** (ISO dates, local standard
  midnight; a full timestamp is UTC); `assess planar-fit` then cuts the
  periods at the timeline's splits *and* at the confirmed breaks (reason
  `confirmed`, under `timeline` and `whole` alike), refitting on its own
  because its settings changed, and `assess changes` no longer searches
  across them. Nothing in the store is touched and no metadata is edited.

Weather is a legitimate cause of a change of the plane (snow, a canopy, a
dry spell) and no instrument event, which is why a confirmed change is not
written into instrument history. On twenty stations none of the proposals
was a documented re-levelling: weeks of spurious winter `w` ending, a snow
cover going, one unexplained; the two croplands were flagged as wandering,
not split.

*Rejected:* the engine applying its own proposals (`periods = detected`): it
would write weather into instrument history, and no user asked for it.
*Rejected:* confirmation through a metadata key (an `instrument.<sonic>.*`
key whose only job is to change): metadata is provided before onboarding, a
change of a slot's resolved metadata re-onboards every later slot for what
is, to the store, a no-op, and the confirmed day is a choice about the fit,
not a fact about the instrument. *Rejected:* the search as a setting of the
planar fit (`detect_periods = propose`, as first built): a question about the
record is not a setting of a fit; it muddled the file, the rerun logic and
the UI's button.

### D11. The search is an optimal partition under a BIC that counts effective slots

One plane per period, boundaries on a grid of local-standard days (a UTC
midnight falls in the working day at American sites; a slot on the day of a
change belongs to the later period), all partitions compared by dynamic
programming on daily moment sums (a segment's residual sum of squares in O(1);
0.1–0.4 s for nine months), the number of boundaries `K` chosen by

`n_eff · ln(RSS_K / n) + (3(K+1) + K) · ln(n_eff)`,  `n_eff = n / tau`.

`tau` is the variance inflation of the regression's scores (`r`, `u·r`,
`v·r`; Bartlett kernel), because slot-mean residuals are strongly
autocorrelated: 0.5–0.6 at half an hour, 0.15–0.25 at a day. **The inflation
does not plateau with the bandwidth** (6–14 at one to two days, 13–45 at ten,
at well-behaved stations): the flow has power at every low frequency, so there
is no true effective sample size to estimate. The bandwidth is therefore
*defined* as `min_days`, the shortest period the search may return:
what varies faster than a period can last is noise, by construction. `tau` is
re-estimated from the residuals of the model in hand, so the search starts
conservative (an undetected change inflates it) and relaxes as changes are
explained, until the partition repeats.

The consequence is deliberate: **a step must stand out against the site's own
wandering.** Where the plane wanders by degrees over weeks (croplands), `tau`
is in the hundreds, nine months are a few dozen effective slots, and nothing is
proposed. That is the right answer to "was the sonic re-levelled on a day?",
and D14 gives such a site its own answer.

*Rejected:*
- *Greedy binary segmentation* (`askew`): misplaces boundaries when there are
  several changes, and its two thresholds (5 % gain, 2°) were set by eye on the
  stations it was then judged on.
- *`tau` from residuals high-passed at `min_days`*: segmentation-free
  and never deadlocked, but liberal: every site's slow wandering becomes
  periods of 0.3–0.8° every few weeks, a rolling window under another name and
  exactly the ramp-into-steps the brief forbids.
- *A block-permutation test of each split*: robust to the `tau` estimate, but
  it answers the same question with the same answer on a wandering site (days
  are not exchangeable under the null either) at a thousand times the cost. It
  remains the natural second opinion on a single boundary; not built.
- *A plateau estimate of `n_eff`*: there is no plateau (evidence, section 1).

### D12. Spurious slots are screened against their own neighbourhood, not against a period

Winter records hold weeks in which 15–30 % of the slots carry a mean `w` of
−0.6 to −0.8 m s⁻¹. Each day's slots are screened against a robust plane
(iterative trimming at 3.5 robust standard deviations) of the days around it,
`min_days / 2` on either side. A short window cannot determine a tilt
(`askew`'s lesson: half-monthly planes put a boundary 14 days off), but only
the scale of its residuals is asked of it, and within its own winds that is
well determined. A window that straddles a change of a few sigma holds two
planes, its scale widens, and both sides survive; across a change of many
sigma (a lag stepping by eight of its quantisation) the robust fit takes one
side and drops the other, so a day that loses more than half its slots is
judged again against its past alone and its future alone, and keeps what fits
either. A slot is spurious only if it fits neither.

The search does **not** use `max_abs_w`: it is a selection on the dependent
variable. A sonic pitched 2.5° sees 0.35 m s⁻¹ in an 8 m s⁻¹ wind, so it
removes 24–32 % of DE-Geb's winter half-months good slots and bad alike,
differently in each period, biases the tilt low, and leaves every spurious slot
between −0.35 and 0. The search has its own wide bound
(`assess.changes.tilt_max_abs_w = 1`); the fits keep `max_abs_w` for parity with EddyPro and gain `robust =
true` (the same trimming; `n_trimmed` per plane), off by default.

*Rejected:* trimming inside each candidate period and alternating with the
search. It was built first and failed on real data: a short real period inside
an under-segmented one is a minority, is trimmed as outliers, and the search
never sees it again (IT-BCi's three weeks, DE-Geb's April). *Also rejected:*
`askew`'s capped absolute residual as the segment cost, which needs a robust
fit per candidate segment (quadratic in days) where screened least squares
needs a 3×3 solve.

### D13. A boundary must also be physical: apart, in every direction, on a day

Beyond the BIC, each boundary must pass three tests, and one that fails is
forbidden (with `min_days / 2` either side) and the partition searched
again without it; everything refused is kept in the file with its reason.

1. **Apart.** The two planes' RMS difference over the winds actually observed,
   *the offset included* (a criterion on the slopes alone missed DE-Geb's
   offset change in `askew`), as pitch at the median wind speed, must exceed
   `k_sigma` (3) times the sampling noise of that very difference,
   `sqrt(tr(M · tau · (C_left + C_right)))`. The threshold is derived from the
   planes' own uncertainty: 0.4–2.2° where something was proposed on the twenty
   stations, up to 4.4° at IT-BCi; a floor in the model's unit
   (`assess.changes.min_size`) exists and defaults to none.
2. **In every direction.** Over terrain that is not a plane the all-direction
   plane follows the wind climatology, and a season of other winds looks like
   a new plane. The separation is measured again direction by direction (a
   plane per 45° bin on either side, compared over the bin's own winds): a
   re-levelled sonic moves every direction's plane, a change of climatology
   none. Two periods that share fewer than two direction bins cannot be told
   apart and are refused for that reason.
3. **On a day.** If one plane drifting linearly in time describes the two
   periods better than two planes do, the change is gradual and no day marks
   it.

Each accepted boundary carries a verdict by the same BIC among the three
sub-models of "two planes": **offset** (common tilt: electronics, firmware, a
swapped head), **tilt** (common offset: a re-levelling) or **both**. With
`intercept = false` the search still fits the offset, because it is looking for
a change, not applying a plane; an *offset* verdict then tells the user that
the plane through the origin cannot follow what happened.

*Rejected:* a fixed separation (2° in `askew`); a joint model with one static
direction-resolved surface and a common plane increment per period, which is
the physically right statement of "the sonic moved, the terrain did not" and
protects against climatology by construction, but whose cost is not additive
over periods, so the exact search is lost. The direction-by-direction re-test
buys the same protection after the fact.

### D14. A plane that drifts is flagged, never cut into steps, and the mode applies nothing to it

Every period gets two diagnostics: a drift test (a plane with coefficients
linear in time against a fixed one; size in degrees between its start and end)
and a **wander** that assumes no shape: the period's 14-day blocks' planes
against the period's own, over the period's winds, RMS in degrees, against the
noise two interleaved halves of a block show. A period whose blocks stray 1°
or more (`TiltModel.wander_size`; one degree is about 7 % of the stress) is
reported as having **no stable plane**, and `describe` says "consider
`window_days`". The wander is a diagnostic of the fit, not of the search: the
planar-fit assessment computes it for every period it fits (`WANDER_BLOCK_DAYS
= 14`) and writes it beside the planes, whether or not anyone asked for changes.

On twenty stations this marks two croplands whose canopy moves the flow
(DE-Geb 1.1° and 1.7°, IT-BCi 2.4°), a mountain grassland (FR-Lqu 1.7°) and a
forest on a slope (IT-Ren 1.6°). A block is judged over its own slots, not the
period's: over the period's regressors a block that saw a narrow range of them
is judged on an extrapolation (found on the time-lag model, where a
fortnight's humidities are narrow).

*Rejected:* falling back to the rolling window inside such a period
automatically (silent, and the window length is a choice); applying the
time-linear plane (the tilt step would extrapolate it, and neither site's
drift was linear); letting the search approximate the ramp (D13.3).

### D15. Sector boundaries can be given or detected, per period, and travel in the file

`sectors = equal` (default, EddyPro's) | `edges` (the boundaries in
`sector_edges`, unequal widths) | `detected`. A period now carries its own
`edges` and each sector its span; the tilt step asks the period for a slot's
sector (`PeriodResult.sector_index`) instead of computing equal widths from
the config, and the neighbour of an unresolved sector is the closest by angle
between centres, not by index. File version 2; a version 1 file reads as
before. `sectors = edges` is what EddyPro's unequal sectors translate to (D8's
caveat; ep2fluxit does not do it yet). `exclude_sectors` numbers equal sectors
and is refused with the other two.

Detected: bins of `sector_bin_deg` (10°) on the circle; bins that cannot stand
(fewer than `min_slots`, narrower than `sector_min_width_deg`) join the
neighbour that costs least; then the cheapest adjacent pair is merged for as
long as that lowers the BIC of D11 (four parameters a boundary). Inliers are
judged against the most flexible model the data allow (the bin's own robust
plane). Each boundary says why it is there (what the BIC would lose without
it, the residual variance it buys, the degrees between the adjacent planes,
the slots either side). There is no unresolved sector by construction. On
twenty stations two or three sectors recover most of what twelve equal ones
do with a quarter of the coefficients (evidence, section 3).

A direction whose residual spread is twice the median bin's is reported as an
**obstruction candidate**; it is neither fitted apart nor excluded.

*Rejected:* exact circular segmentation by dynamic programming: bottom-up
merging recovered the boundaries of the synthetic tests to the bin, so the
exact search has nothing to fix yet.

### D16. No sectors at all: the tilt as harmonics of wind direction

`sectors = continuous` ([`planar-fit-continuous.md`](planar-fit-continuous.md)
for the mathematics). A rigidly tilted sonic sees `w = b0 + U g(ψ)` with
`g` one harmonic of the wind's azimuth; the continuous fit lets `g` have up
to `harmonics_max` (3) and a direction-independent term (a cone), the order
and the cone chosen by the BIC of D11. The planar fit is the first
harmonic: `K = 1` without the cone rotates a slot bit-identically to
`planar_fit`. Each slot is rotated with the tangent plane of the fitted
surface at its own mean wind (the pitch from `g`, the roll from `g′`), then
yawed; the file carries the harmonics per period with each term's amplitude
in degrees and what the BIC would lose without it; the slot records
`ROTATION_PLANAR_FIT_FALLBACK = 4` and the order applied. There is no
boundary and so no step in the fluxes between neighbouring directions,
and no unresolved sector.

On twenty stations the mean `w` left in the slots is that of the detected
sectors (within 0.2 cm s⁻¹ at fifteen, better at three), with a quarter of
the coefficients; twelve equal sectors stay best at two sites, which is the
fit's limit (a smooth function cannot follow an edge) and the reason the
sectors remain. The cone is a warning where it is large: it is what a mean
`w` wandering in time looks like to a model of direction.

*Rejected:* splines or a local (kernel) regression in direction — the
harmonics are linear, nested on the planar fit, periodic by construction and
two parameters each under a BIC that already exists; a spline's knots are
sector boundaries under another name. *Against Ross and Grant (2015), read in
full:* the same tangent-plane geometry (their `k̂ = î × dî/dθ` is this normal),
a different estimation — they fit the angle by nonlinear least squares with
`N = 4` chosen by hand and no offset, which they list as a disadvantage; this
fits `w` linearly with the offset kept and the order chosen by the BIC
([`planar-fit-continuous.md`](planar-fit-continuous.md)).

## Parity review against EddyPro's source (2026-09-10)

Read side by side with `src_common/planarfit_rotation_matrix.f90`,
`planar_fit_aux_params.f90`, `src_rp/tilt_correction.f90`,
`fix_planarfit_sectors.f90` and the planar-fit pass of `eddypro-rp_main.f90`.

Identical: the normal equations (EddyPro builds and inverts the 3x3 moment
matrix, fluxit solves the same system by least squares); the unit normal
and the matrix element for element, with the same pitch/roll naming; the
2x2 reduction for the no-bias plane; sector choice by the slot's
pre-rotation mean wind direction; the per-slot yaw after the plane; the
double rotation for a slot whose sector has no plane, and for every slot
when no sector has one.

Differences, all deliberate, all small:

- **`w_max` is one-sided in EddyPro** (`w > w_max`); fluxit drops
  `|w| > max_abs_w`. A large negative mean `w` is as unphysical as a
  positive one.
- **EddyPro also drops slots faster than 20 m/s**, hard-coded; fluxit has
  `max_wind_speed`, default 20.
- **`b0` comes off before the rotation in fluxit** (Wilczak's `P(u - c)`);
  EddyPro subtracts it from the rotated `w` afterwards, optionally. For
  tilts of a few degrees the two differ by `b0 . sin(tilt)`, well under a
  millimetre per second.
- **An empty sector borrows from its angularly closest neighbour**; EddyPro
  searches clockwise or counter-clockwise as configured.

## First real-data run

US-Jo3 (CSAT3B + LI-7500DS, SmartFlux 3), November 2021, 882 slots,
`n_sectors = 4`, `min_slots = 30`: 763 slots used (119 below the wind
speed floor), one period, all four planes resolved. Pitch −1.3° to
+0.8°, roll +0.2° to +1.2°, w offset +0.02 m/s in every sector, residual
rmse 0.013–0.019 m/s. The assessment took 1.6 s on the reduction, and
`fluxit process` then rotated all 882 slots with their own sector's plane
(no fallbacks), the angles reaching `ROT_PITCH` / `ROT_ROLL` / `ROT_YAW`
in the output.

## Not done

Kept in `../NEXT.md`, "Tilt correction", and not repeated here:
parity against an EddyPro planar-fit run, ECPack's single-slot planar fit, a
quadratic surface, weighting the slots, the rotation's fallback when its
inputs are missing, and what the detection leaves open (a multi-year record,
a permutation test, the next models of `assess changes`).
