# Time-lag optimisation

Canon. The design of `fluxit assess timelag`, the `optimized` timelag
method that consumes it, and lag inheritance between gases of one
analyser. Implemented 2026-09-12; configuration in `docs/CONFIG.md`
(*Timelag compensation*).

## What it is

Time-lag optimisation runs covariance maximisation with a wide window over
the record, then reduces the lags it found to, per gas, a typical value
and a plausibility window, and processes the record searching only inside
that window with the typical value as the fallback. Water vapour is
treated per relative-humidity class, because in a sampling line the H2O
lag grows with RH through sorption on the tube wall. Since fluxit-176 it
is the default method (decision 15). Every peak it and the reduction seek
is the covariance maximum of the signals as they are (decision 4);
fluxit-188 sought them on first differences for a day, and fluxit-193
reverted it (decision 18).

**Sign.** Every lag fluxit finds, stores, applies and reports is positive
where the gas comes after w: the step shifts such a gas earlier by its lag
(`_apply_shift`). The stored `CCF_<x>_<y>` is positive where `x`, the pair's
first in sorted order, comes late, and the view turns it into the order the
columns are asked in. `tests/test_lag_sign_bench.py` delays csi-week's CO2
by five samples and checks that every one of these moves by +0.5 s and that
the compensation undoes the delay (fluxit-232). An open path's lag takes
either sign, so its window is symmetric round the nominal (`search_window_s`),
and a declared nominal keeps its sign: negative where the records lead w
(decision 20).

FluxIT gets it out of the store. The reduction already runs covmax on
every slot with the wide physical windows (`compensate_timelag.search_window_s`;
`_run_reduction_pipeline`
pins `raw.compensate_timelag = covmax`; `covmax_pw` at recipe v40 alone), and since recipe v7 it keeps what
it found: per gas column, the covariance peak (`timelag_actual_<col>`),
the applied lag, the nominal lag, the window and whether the peak was
inside the window (`timelag_method_<col>`: `covmax` or `default`). The
assessment is then a fit over `summary.parquet`, like the planar-fit and
spectral assessments, and costs seconds instead of a pass over raw data.
Since recipe v34 a sorbing gas on a closed path, and since v39 every gas,
is the exception: the reduction takes a first look at it (up to 20 s for
the sorbing gas, inside its physical window for any other) and decides it
inside the window this assessment finds over those first looks (decisions
10 and 17).

## Decisions

1. **The per-slot lags live in the reduction summary, not in a separate
   product.** They are one row per slot like everything else the
   assessments read, and they cost nothing extra: covmax runs in the
   reduction regardless. *Rejected:* a separate timelag pass over the
   store (a second read of every slot for numbers already computed);
   keeping them only in the process output (which depends on the user's
   own timelag method and so cannot serve as the assessment's input).

2. **Statistic per gas: the median of the peaks found inside the window,
   and a window from the low/high percentiles widened to at least a
   minimum half-width around the median.** Percentiles are robust to the
   long tail of wrong peaks that a wide window produces on weak-flux
   slots; the minimum half-width keeps a well-behaved gas searchable when
   its lag is nearly constant. Only slots whose peak was inside the
   window count (`peaks_only`): an edge-fallback slot recorded the
   nominal, not a measurement. *Rejected:* mean ± k·SD (not robust to
   the tail); a fixed window around the median (loses the information in
   the spread; EddyPro's own windows are set from the spread of the
   lags it found).

3. **Sorbing species on closed-path analysers by RH class, everything
   else as one population.** The RH dependence is sorption on the
   sampling line's walls, so an open-path analyser's H2O is one
   population (its `path_type` is read from the base metadata). Classes of
   `rh_class_width` % from 0 to 100, closed at the top; a class with fewer
   than `min_slots` votes is unresolved and pooled into a resolved one
   (decision 14), or, with no class resolved, the slot falls back to the
   gas's overall statistics at process time. The RH used to build the
   classes is the summary's `rh` (biomet RH when the slot uses biomet for
   thermodynamics, else the estimate from the slot's own H2O, sonic and
   pressure means; never a raw-file RH column); the process phase
   recomputes the same RH for the slot it processes
   (`onboard_products.classing_rh`, the one classing RH of the engine,
   `DESIGN.md` D21) so a slot lands in the class it was assessed in. *Rejected:* classes
   by month or wind speed (the mechanism is sorption, which RH drives);
   cell RH from the analyser (would be the better predictor for a
   closed path, but it is not in the summary today; revisit when it is).

4. **`optimized` is covmax inside the assessed window with the assessed
   median as fallback; a gas the assessment does not resolve gets plain
   covmax.** Both seek the peak on the cross-covariance of the signals as
   they are -- the covariance the flux is -- and so does the reduction
   (decision 18 tried first differences and was reverted). For water in a
   tube, sorption delays the signal by a different time at each frequency;
   covariance maximisation removes as much of that delay as one shift can,
   where the flux is carried, and what one shift cannot remove is left to
   the spectral correction. When it fails, the failure shows: the largest
   covariance sits on the window's edge, which is a slope, not a lag, and
   the fallback stands in. The fallback to the typical lag rather than the
   metadata nominal is the point of the exercise. Every slot records the class it fell in
   (`TIMELAG_CLASS_<VID>`) and how the lag was decided
   (`TIMELAG_METHOD_<VID>`: `optimized` / `optimized_default`), because
   which lag was applied decides which spectral transfer-function
   convention is consistent for that slot
   (`docs/design/cospectral-tf-and-timelag.md`). *Rejected:* applying the
   assessed median as a constant lag (loses the per-slot information the
   search recovers where the flux is strong; available anyway through
   `constant` with a per-VID nominal).

5. **Lag inheritance is per analyser and never for sorbing species.**
   With `inherit_from = CO2`, a non-sorbing gas measured by the same
   analyser (same VID instrument handle) as CO2 takes CO2's decided lag:
   the two are drawn through one line and cell and share the transport
   delay, and the CO2 flux makes the search reliable where a CH4 or N2O
   flux does not. H2O and NH3 keep their own decision, since their lag
   depends on RH, not on the line alone. A gas on another analyser keeps
   its own decision too, whatever its species. An optional local
   refinement (`inherit_refine_s`) searches ± that many seconds around
   the donor's lag and keeps the donor's lag when the peak is on the
   edge. What happened is recorded (`inherited` / `inherited_refined`,
   `TIMELAG_DONOR_<VID>`). *Rejected:* inheritance by species across
   analysers (a separate N2O line has its own delay); silent inheritance
   (a borrowed lag is a different lag, and the spectral correction has to
   know).

6. **The assessment is auto-run before `process` when `optimized` is
   selected and the file is missing**, like the planar fit. A summary
   older than recipe v7 has no lags to assess and says so.

7. **The covmax search windows stay fixed physical bounds round the
   nominal** (`search_window_s`, justified in `CONFIG.md`). Five knobs
   documenting a configurable window (`covmax.search_window*`,
   `covmax.max_deviation`) were in `CONFIG.md` and the driver docstring
   but read by no code; they were removed rather than wired, because the
   windows the e2e comparisons were validated with are the fixed ones,
   and the assessment now provides the data-driven window that a knob
   would have approximated by hand.

8. **Periods (2026-09-22).** The record is cut where the metadata of the
   sonic or of an analyser the lags involve changes, and at the days the
   user confirmed in `optimized.period_breaks` (what `fluxit assess
   changes` proposed, [`changes.md`](changes.md); or a field log). Each
   period gets its own per-gas and per-RH-class statistics, the whole
   record's stand in where a period leaves a gas unresolved, and
   `optimized` takes the period holding the slot. File version 2; a
   version 1 file reads as one open period. *Rejected:* periods from the
   changes assessment applied on their own (D10 of `planar-fit.md`: the
   engine applies nothing it found itself). *Open:* a rolling window; on
   twenty stations fourteen have no stable H₂O lag over nine months
   (`../evidence/2026-09-22-timelag-changes.md`).

9. **The EddyPro converter maps `tlag_meth = 4` to `optimized`
   (2026-11-11).** What has a key is carried: the subperiod (`to_subset`,
   `to_start_*`/`to_end_*` -> `start`/`end`, written as EddyPro has them
   with an info caveat that FluxIT reads them as UTC) and the number of RH
   classes (`to_h2o_nclass` = n -> `rh_class_width` = 100/n; one class for
   n ≤ 1). What has none carries a warn caveat each: an n that does not
   divide 100, the plausibility range `to_pg_range` (EddyPro's median ±
   k·MAD/0.6745 against FluxIT's percentiles), the minimum fluxes
   `to_*_min_flux`, user search windows `to_*_min_lag`/`max_lag` (a bound
   below -1000 is EddyPro's "automatic"), and `to_mode` ≠ 1, where EddyPro
   reads its own optimisation file. *Rejected:* `covmax_pw` with a caveat
   that FluxIT has no optimisation (true before decision 1, written until
   this one); translating `to_pg_range` into percentiles through a normal
   distribution (a number for a different estimator, which would look
   carried while it is not).

10. **The reduction's window for a sorbing gas on a closed path is found
    from the data, per RH class (recipe v34, 2026-11-18, fluxit-156).**
    EddyPro's SetTimelags window for H2O is nominal + 10 x nominal + 0.3 s;
    on a short tube (station long: 0.16 s) it ends at 2.05 s while the
    humid half-hours' lag is near 4 s, and 38 % of the slots sat on its
    edge, so the assessment fitted to them was fitted to a truncated
    distribution. Now the reduction looks for such a gas from EddyPro's
    lower bound up to 20 s, the reach of the stored cross-correlations
    (`sorbing_first_look_s`, the recipe's; `timelag_firstlook_<col>`, NaN
    on the edge); `reduce._default_timelag_assessment` fits this assessment, at its
    default settings and with the metadata's periods, to the record's first
    looks (`with_first_looks`), and decides each slot inside its period's
    and RH class's window with the class median as the fallback -- the
    `optimized` rule, labelled as `optimized` labels it. A slot whose first
    look lies strictly inside its window keeps its lag to the last bit (the
    decision is taken on the first look's covariances), so only its summary
    record of the window is rewritten; the others are reduced again. The
    windows depend on the first looks alone, so the pass converges in one
    step and a second `reduce` finds nothing to do. `fluxit assess timelag`
    and `assess changes` read the first looks too, for the same reason.
    Passive gases, open paths and `process` kept EddyPro's windows (until
    decision 17 for the first two).
    *Rejected:* the first look taken from the stored cross-correlations
    before compensation (recipe v33): beyond ±2 s they are stored at every
    8th sample, too coarse to place a 4 s peak; reducing every slot twice
    (the first pass with the first look, the second inside the windows):
    twice the cost for the slots, most of them, whose lag the window does
    not move; the project's `optimized.*` knobs for the reduction's fit
    (the reduction reads no project choices).

11. **The fit that gives the reduction its windows is the station's default
    time-lag assessment (2026-11-18, fluxit-164).** Decision 10's fit is
    onboarding's step after the reduction, named *default time-lag
    assessment* in the log and in its progress line, and kept as
    `ec/assessment/<seconds>/default/timelag_assessment.json` through the
    io `fluxit assess timelag` writes with, so a UI opens it without
    running anything. Its record holds no knob (the defaults) and the
    reduction's signature; the file is rewritten only when the fit changes.
    The default planar fit and spectral assessment follow it, saved the
    same way. A user's version of any of them is a fit over the stored
    reduction (decision 12) and never reduces again. *Rejected:* a name of
    its own (`onboarding`) beside `default`: a pipeline that names no
    assessment reads `default`, and a UI already lists it; keeping the
    fit inside the reduction unsaved (fluxit-156), which left the windows
    the store was reduced in invisible and made the log read as a second
    reduction.

12. **A user's version of the time-lag assessment is fitted from the stored
    products only, with a reach and a minimum flux (2026-11-18,
    fluxit-164).** Any knob of this assessment, through `fluxit assess
    timelag [--name N]`, `run` or a UI, refits over the stored
    reduction: never from the high-frequency data, never with a re-reduce.
    Two knobs are its own. `reach_s` is how far from zero a lag may be,
    within the stored cross-correlations' 20 s: a slot whose peak lies
    beyond it, or whose first look sat on the 20 s edge, is sought again
    inside it in the stored cross-correlations before compensation
    (`timelag_io.lag_view`, `timelag_assessment.within_reach`), over the
    window the reduction searched (for a sorbing gas's first look, from the
    sorbing window's lower bound; for any other first look, its physical
    window, decision 17) cut at ± the reach; a peak strictly inside is its lag, one on
    the range's edge does not vote, as the 20 s edge does not. Beyond ±2 s
    the stored grid is every 8th sample (0.4 s at 20 Hz), of the order of
    the windows' 0.3 s minimum half-width: the price of never reading the
    high-frequency data. `min_flux_<species>` is the weakest flux
    |`cov_w_<col>`|, in that column's unit (kinematic for a mixing ratio,
    mol m⁻² s⁻¹ for a molar density; decision 19), whose half-hour votes for a window
    (`timelag_assessment.votes`, the selection the statistics take and a
    UI draws). An unset reach leaves the fit as it was; an unset minimum is
    the default one (decision 13). *Rejected:* a minimum
    flux in mol m⁻² s⁻¹ converted with a per-slot air density (not every
    summary carries one, and the spectral assessment's `min_cov_w_gas`
    already sets the covariance-space convention); a minimum correlation
    (Grey named a flux); half-hours beyond the reach simply not voting
    (drops those whose true peak lies inside the reach while their largest
    lies beyond it); re-searching from the stored high-frequency data (a
    user's version must not read it).

13. **Only a flux strong enough for its lag to be found votes, by default
    too (2026-11-20, fluxit-175).** A lag is the position of the
    cross-correlation's peak, and that peak stands above the correlation's
    noise only when the flux does: in a weak-flux half-hour the largest
    |correlation| within ±20 s is as often a random excursion as the
    transport delay, and it lands anywhere in the search. Such half-hours
    are many at night and in humid weather, so with every peak voting the
    humid classes' windows reached the edge of the search (17–18.5 s for
    H2O on station long), set by noise. Every gas therefore votes with a
    minimum kinematic flux, by default the one the spectral assessment
    screens its half-hours with (`min_cov_w_gas` and its per-gas overrides,
    read through `spectral_assessment.default_min_cov_w_gas`, the one
    place): about |LE| 20 W m⁻² for H2O, 2 µmol m⁻² s⁻¹ for CO2, 10 nmol
    m⁻² s⁻¹ for CH4 and 1 nmol m⁻² s⁻¹ for N2O and any other gas (until
    fluxit-203 every gas but H2O took CO2's, which no methane flux reaches,
    so CH4 never voted) — the same physical question, whether a covariance carries
    enough signal to describe the transfer of the gas, asked of the same
    half-hours. `min_flux_<species>` replaces it for one gas; `0` lets
    every peak vote. Each column of the assessment records the minimum it
    voted with (`min_flux`). *Rejected:* a minimum of the time lag's own
    (two numbers for one question, drifting apart); a minimum correlation
    coefficient (it depends on the analyser's noise and the averaging,
    where the flux is what the user reads); keeping every peak by default
    and leaving the minimum to a user's version (the default windows the
    reduction searches would stay set by noise).

14. **A class too thin to resolve is pooled into the nearest resolved
    drier class (2026-11-20, fluxit-175).** With the minimum flux of
    decision 13, the humid classes keep few votes: on station long's two
    months fewer than 30 per 5 % class above 60 % RH. Falling back to the
    gas's overall window gave those half-hours a window (0.45–1.95 s)
    narrower than the lags their own strong-flux half-hours show. Instead,
    each class with fewer than `min_slots` votes — none at all included —
    goes into the nearest class that resolves on its own votes and is
    drier, or, with none drier, the nearest resolved one; the target's
    window is fitted once over its votes and theirs, and serves both
    (`timelag_assessment._pool_thin_classes`). The lag changes with RH
    through sorption, so the neighbouring class in RH is the nearest in
    lag, and the thin class's own lags still widen the window it gets;
    drier first, as the spectral assessment pools a thin humid class into
    the one below it (`pooled_classes` there too). Each column records
    `{thin class: target}` under `pooled_classes`; a thin class keeps its
    own statistics, unresolved, for display. The same rule fits a user's
    version, which differs only by its knobs. *Rejected:* the overall
    window (narrower than the humid lags); pooling thin neighbours with
    each other until they resolve (a class of humid stragglers spanning
    30 % RH, its window set by whichever of them dominate); the nearest
    resolved class whichever side (a humid class next to a resolved wetter
    one would take the longer window, which no strong-flux half-hour of
    its own asked for). The reduction's windows (decisions 10-11) follow
    13 and 14: `REDUCTION_RECIPE_VERSION` 37, every store reduced again.

15. **A project that names no method runs `optimized` (2026-11-20,
    fluxit-176).** Until then it ran `none`, lag 0, which is wrong by the
    transit time on every closed path and by seconds for humid-air H2O
    (station long: 2,593 of 2,920 H2O half-hours beyond 1 s). With a store
    the record is there to assess, the station's `default` assessment is
    made at onboarding (decision 11), and `process` fits its own first
    when that one does not serve: the default needs nothing a store does not
    already have, on a closed path and an open one. `compensate_timelag.
    timelag_method` is the one reader of the key, so the step, the run's
    schema and assessments, the trace and the cospectral fit's lags agree;
    `process` says the default once (`name_default_timelag`) before
    anything reads it. A run without a store, or from a store with no
    reduction over its period, has no record to assess and runs `covmax`,
    which is what `optimized` does for a gas the assessment does not
    resolve; only that fallback is written into the run's settings, so that
    the reuse cache's identity, which is the project's settings with an
    absent key meaning the code's default, tells the two computations apart
    (`RAW_PIPELINE_VERSION` 17 for the changed default). `none` stays a
    method a project can name. *Rejected:* `covmax` as the default with a
    store (the window round a geometry's nominal, which sorption and flow
    drift make wrong, and no fallback but that nominal); filling the key in
    the project loader (a UI's assessment calls and the trace's bare
    settings would not pass through it and would disagree with a run);
    writing `optimized` into a run's settings (the cache identity would
    differ from the one `reuse_status` computes from the project);
    `optimized` stopping a `process` on an onboarded, unreduced store, which
    under `none` ran.

16. **A first look votes with its own covariance (2026-11-20, fluxit-180).**
    Decision 13's vote read `cov_w_<col>`, the covariance at the lag the
    reduction applied, and decision 10's pass then moves that lag for the
    slots it reduces again inside their windows: a half-hour near the
    minimum flux could vote for the windows and lose its vote under them,
    so the default was not a fixed point (station long: a fit at the
    defaults of the reduced store kept 659 H2O votes against the saved 665,
    and RH 90–100 % moved from 1.25–4.65 s to 1.29–4.07 s). The reduction
    now stores, beside each first look, the covariance at its peak
    (`timelag_firstcov_<col>`, formed exactly as `cov_w_<col>` is, so that
    where the first look is the lag applied the two are the same number),
    and `with_first_looks` gives it to the vote wherever the first look
    found a peak. The windows then depend on the first looks alone, and a
    fit at the defaults of the reduced store is the saved default to the
    last bit. A first look on the 20 s edge keeps the stored `cov_w_`: it
    votes only when a user's reach finds it a peak (decision 12), at a lag
    no covariance was stored for. `REDUCTION_RECIPE_VERSION` 38.
    *Rejected:* taking the flux from the first look's cross-covariance
    array (it is centred on the whole series rather than on the shifted
    one, so it differs from `cov_w_` in the last bits, and under prewhitening
    it is not a flux at all); the covariance at an edge peak for an edge
    first look (larger than at any peak a reach finds inside it, so a
    weak half-hour would vote by its edge); refitting until the votes stop
    moving (more passes over the store for what one stored number fixes).

17. **Every gas is reduced in its window (2026-11-20, fluxit-182).**
    Decision 10 applied the default assessment's windows to sorbing gases
    on a closed path only, so every other gas was stored at the peak of its
    physical window round the nominal while the default pipeline
    (`optimized`) applies the peak inside the window the same assessment
    already fits for it (station long's CO2: 0.00-0.50 s inside 0-0.80 s):
    the stored cospectra needed a turn even under the default method. Now
    every gas, closed and open path, gets a first look
    (`timelag_firstlook_<col>`, `timelag_firstcov_<col>`) and, after the
    default assessment, the half-hours whose lag its window moves are
    reduced again inside it -- by RH class where the gas has classes, its
    overall window otherwise. The first look of a gas other than a sorbing
    one on a closed path is its physical window itself
    (`compensate_timelag.first_look_window_samples`): on a closed path 0 to
    3 x the tube's transit time + 0.3 s, on an open path ±(2 x the
    separation's delay + 0.3 s). The transport delay has no other source,
    so no lag lies outside it, and the data agree: station long's CO2 peaks
    lie inside 0-0.8 s, none between 0.8 and 2 s (fluxit-173). On the first
    pass that is plain covmax's decision to the bit. A gas whose window is
    not resolved (fewer than `min_slots` half-hours clear its minimum flux,
    as a CH4 or N2O flux often does not) keeps its first look and is not
    reduced again for it; the log says so, and the assessment marks it
    unresolved. A slot is reduced once for all its gases, so the cost is
    the half-hours that only a non-sorbing gas moves. `REDUCTION_RECIPE_VERSION` 39.
    *Rejected:* a first look as wide as the sorbing one (20 s) for every
    gas: a passive gas's peak beyond its tube's reach is a slow
    co-variation, not a transport delay (fluxit-173: 198 of long's 247
    edge half-hours peak 5-20 s away), and it would vote; borrowing an
    unresolved gas's window from another gas on the same analyser
    (Grey's question, not taken here); keeping passive gases at the
    physical window's peak and turning their cospectra at every process.

18. **Every peak is found on first differences (2026-11-20, fluxit-188;
    Grey) -- reverted the same day (fluxit-193; Grey).** Every lag search of the default time-lag pipeline now seeks
    the covariance peak on the cross-covariance of the first differences
    of w and the gas, as `covmax_pw` does
    (`compensate_timelag._seek_covariance`, `SEEK_ON_DIFFERENCES`). That
    covers the reduction's first look and its decision inside each gas's
    window (the recipe runs `covmax_pw`, recipe v40), `optimized`'s search
    inside the assessed window at a run, its search round the nominal for
    a gas the assessment does not resolve (labelled `covmax_pw`) and an
    `inherit_from` refinement. Differencing whitens the two series' red
    spectra, so the peak is sharp and noise or a slow drift picks the lag
    less often. The flux stays the covariance of the signals as they are,
    at that lag (`timelag_firstcov_<col>`, `cov_w_<col>`). The edge rule
    is unchanged as a rule, but it now reads a sharper curve. When a lag
    lies well outside the window, the differenced curve inside the window
    holds no slope down to the edge, so its largest value is a noise peak
    inside; the edge fires only when the lag lies within the tube's smear
    of the edge. The reduction keeps the differenced cross-correlation
    beside the plain one (`correlations/`' `DCCF_<x>_<y>`), so a lag sought
    again in the store is sought where the step sought it: a user's reach
    (`within_reach`) and the spectral fit's relag (`pipeline_lags`) under
    `optimized` and `covmax_pw`. The plots, and anything else that reads
    the plain curve's values, keep `CCF_`. `RAW_PIPELINE_VERSION` 18.
    On station long (fluxit-188), CO2 hardly moves: same window
    (-0.10-0.50 s), 196 edge half-hours instead of 548, mean FC +0.7 %.
    H2O's lags move to the gas's transit time. By RH class, its windows
    are 0.15-0.75, 0.30-0.90, 0.70-1.55, 1.00-2.27 and 1.25-4.65 s on the
    plain curve, and -0.05-0.55, 0.00-0.60, 0.05-0.65, 0.10-0.70 and
    0.30-11.75 s on first differences. Above 90 % RH, where the tube has
    damped the high frequencies differencing leans on, the votes scatter
    over 11 s. Mean LE falls 6.7 %, being the covariance at a lag shorter
    than its peak.
    *Rejected:* Vitale et al. (2024)'s AR prewhitening (`vitale_pw`)
    inside the windows. It fits an AR model per series and slot, and was
    computed on station long for comparison only (fluxit-188's report).
    Deriving the differenced curve from the stored `CCF_` as its negative
    second difference was rejected too: beyond ±2 s the stored axis keeps
    every 8th sample, so that curve cannot be had there.

    **Reverted on 20 Nov 2026 (Grey, fluxit-193; recipe v41,
    `RAW_PIPELINE_VERSION` 19).** Every peak is sought on the plain
    cross-covariance again, as decision 4 says: the reduction's first look
    and its decision in the window (the recipe runs `covmax`), `optimized`
    at a run, its search round the nominal for a gas it does not resolve,
    an `inherit_from` refinement, a user's reach and the spectral fit's
    relag under `covmax` and `optimized`, which read `CCF_`. For water in a
    tube, sorption delays the signal by a different time at each frequency.
    Covariance maximisation removes as much of that delay as one shift can,
    where the flux is carried, and when it fails the failure shows at the
    window's edge. First differences follow the fast part of the signal,
    which sorption delays least: on long they found the air's transit time
    only (H2O 0.25-0.60 s instead of the RH-dependent 0.45-2.55 s), left
    the whole sorption delay to the cospectral transfer function's
    two-parameter fit, and above 90 % RH their peaks were noise that stayed
    inside the window (lags 0.30-11.75 s, 21 of 1,750 half-hours on the
    edge). Kept: the stored `DCCF_<x>_<y>`, `covmax_pw` as a method a user
    can name (seeking on `DCCF_`, its relag too) and `_seek_covariance`.
    The alternatives -- first differences, AR prewhitening -- are left for
    a study after the AGU demo, across sites, seasons and instruments, not
    on long alone.

19. **An open-path gas's default minimum is compared in its own unit
    (2026-11-21, fluxit-194; recipe v42).** The default minimum of
    decision 13 is a kinematic |w'c'|, mol mol⁻¹ m s⁻¹, the unit the
    reduction stores a mixing ratio's `cov_w_<col>` in. A molar density's
    `cov_w_<col>` is a flux in mol m⁻² s⁻¹, so compared unconverted the
    default stood for a flux about 40 times weaker than for a closed path,
    and noise peaks voted for an open-path gas's windows. For a
    molar-density column the default is now multiplied by the median over
    the reduction's half-hours of its own dry-air molar density
    (`dry_air_molar_density`, `timelag_assessment.dry_air_density`), the
    density a UI converts a typed minimum with; a reduction without one
    takes the density the defaults were derived at (101 325 Pa, 293.15 K,
    about 41.6 mol m⁻³). The whole reduction's median serves every period,
    the changes assessment and a UI's drawing, so they keep one
    selection. A `min_flux_<species>` the user sets is taken as it is, in
    the column's unit. *Rejected:* a density per half-hour (the column
    would record no single minimum, and a half-hour with no density would
    lose its vote); the median of each period or of `start`/`end`'s window
    (a UI's drawing of the whole record would then disagree with the
    statistics). The conversion is one function,
    `timelag_assessment.in_column_unit`; the spectral assessment's own
    `min_cov_w_gas` / `max_cov_w_gas` screen takes it too (fluxit-198).
20. **A declared nominal keeps its sign (2026-11-24, fluxit-242; recipe
    v48, raw pipeline v22).** A station whose records lead w by a fixed
    offset (csi-week: the LI-7500A's gases by 0.11-0.16 s, the LI-7700's
    CH4 by 0.34-0.38 s, fluxit-232) declares a negative nominal, and every
    window is placed round the signed value (`search_window_s`,
    `_sorbing_window_s`, `first_look_window_samples`): an open path's is
    centred on it, `nominal ± (2 × max(|nominal|, 0.3 s) + 0.3 s)` -- the
    offset moves the window and never narrows it below the undeclared
    ±0.9 s, since it says nothing of the separation; a closed path's
    keeps its shape, `[nominal − 2 s, nominal + 2 × |nominal| + 0.3 s]`
    (`10 ×` for a sorbing gas), and its floor of 0 goes wherever a nominal
    is declared, of either sign (`floors_at_zero`; fluxit-244, recipe v50,
    raw pipeline v24, DESIGN.md D38 -- fluxit-242 lifted it only for a
    negative nominal), for the physical windows and for the windows the
    assessment found alike. The floor says a closed path cannot see the
    air before the sonic does; a declaration says where the records place
    the gas, and an artificial shift in the data can place it anywhere. A
    nominal fluxit estimates from the tube's geometry is no declaration
    and keeps the floor, so a station with no declared nominal is reduced
    and processed as before. The reduction records per gas whether the
    nominal was declared (`timelag_declared_<col>`), which every re-seek in
    the stored products reads. *Rejected:* a
    symmetric window round a closed path's nominal (a new shape for every
    closed path, where only the offset was asked for); taking EddyPro's
    min/max window as the search window (a window is justified by the
    physics and the data).

## Interaction with the spectral correction

The transfer function that multiplies the cospectrum depends on which lag
was applied: nominal transport delay, covariance-maximised, or borrowed.
`optimized` and inheritance both change the applied lag, and both record
it. `docs/design/cospectral-tf-and-timelag.md` carries the derivation and
what follows for the correction factor.
