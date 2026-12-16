# The cospectral transfer function is tied to the time-lag method

Status: **audit, 2026-09-12. No flux has changed, and none of this is
scheduled.** *Scheduled 2026-10-08 on the publication of Faurès et al.
(2026); Route B. Still no flux has changed.* Its last section, *The routes, when the time comes*, is the
brief for the decision itself, written to be read on its own when it is
taken. One enabling change has landed since the audit and is folded into
that section: the reduction keeps the quadrature spectrum (recipe v9), which
frees the lag axis of every stored cospectrum and so removes an assumption
all three routes were written under. It changed no correction and no flux.
It records what the in-situ spectral correction applies today, what that
is consistent with, and what follows. The derivation, the synthetic-data
demonstration and the audit of EddyPro and FreqCor are in
the spectral-corrections review (Sections 3.2–3.5; moved out of the
repository on 2026-10-07 —
`../teaching/spectral-corrections/README.md`
says where) and
`../teaching/spectral-corrections/sqrt_problem_simulation.py`;
this note cites them and does not restate their numbers beyond what the
FluxIT case needs.

## The relation

A transfer function fitted to a ratio of **power spectra** (gas against
sonic temperature) is $G(f)=|h(f)|^2$, the squared gain of the scalar
channel. What multiplies the **cospectrum** is

$$\frac{\mathrm{Co}_m}{\mathrm{Co}}=\sqrt{G}\,\cos\!\big(\phi_h(f)+2\pi f\,t\big)$$

where $\mathrm{Co}_m$ is the cospectrum of $w$ with the measured scalar
after the scalar has been shifted by $\Delta+t$ ($\Delta$ the air transit
time, cancelled exactly by the shift because it is a pure delay common to
every constituent), $\phi_h$ the phase of the
channel's response, and $t$ whatever shift the processing applied beyond
$\Delta$. The square root is always there; the second factor depends on the
channel's phase and on the lag procedure. For a first-order (RC) channel
$\cos\phi_h=\sqrt{G}$ identically, so:

| lag applied to the flux | RC-type channel | linear-phase attenuation (tube dispersion, path averaging, separation) |
|---|---|---|
| the air transit time only ($t=0$) | $G$, exact (Eugster & Senn 1995; Horst 1997; the EddyPro 5.2.0 change) | $\sqrt{G}$, exact |
| covariance maximisation ($t=t^*\approx0.5$–$0.8\,\tau$, $\tau=1/(2\pi f_c)$) | $\Lambda_{t^*}=\sqrt{G}\cos(\phi_h+2\pi f t^*)\approx\sqrt{G}$ below $f_c$ (Peltola et al. 2021, $HH_p$) | $\sqrt{G}$, exact |

A lag borrowed from another scalar or from a class default applies
$t_{applied}-\Delta$, which is neither $0$ nor the channel's own $t^*$; the
review's third row ($\sqrt G\cos(\phi_h+2\pi f t_{applied})$) covers it.
For a sorption-type response (H₂O in an aged line) neither closed form is
exact at any lag.

**The transfer-function definition and the time-lag method are one
decision, not two.**

## The $|H|^2$ derivation, with its premise

Let the measured scalar be $c_m=h*c$ with $h(f)=|h|e^{i\phi_h}$, causal, and
let $w$ and $c$ have one-sided cross-spectrum $S_{wc}=\mathrm{Co}+iQ$. Then

$$S_{c_mc_m}=|h|^2S_{cc}=G\,S_{cc},\qquad S_{wc_m}=h\,S_{wc},\qquad
\mathrm{Co}_m=\mathrm{Re}(hS_{wc})=|h|\big(\mathrm{Co}\cos\phi_h-Q\sin\phi_h\big).$$

With the atmospheric pair in phase ($Q=0$), $\mathrm{Co}_m/\mathrm{Co}=|h|\cos\phi_h$.
For the first-order filter $h=1/(1+ix)$, $x=f/f_c$:
$|h|=(1+x^2)^{-1/2}$ and $\phi_h=-\arctan x$, so $\cos\phi_h=(1+x^2)^{-1/2}=|h|$
and

$$\frac{\mathrm{Co}_m}{\mathrm{Co}}=|h|\cos\phi_h=|h|^2=G .$$

This is right, and it is the reason the power-spectral $G$ can be applied
to the cospectrum unrooted. **Its premise is that the filter's phase
$\phi_h$ reaches the cospectrum untouched** — that the scalar was shifted
by the air transit time $\Delta$ and nothing more. Any further
shift $t$ multiplies $h$ by $e^{i2\pi ft}$, and for the RC filter

$$\Lambda_t(f)=\frac{\cos(2\pi ft)+x\sin(2\pi ft)}{1+x^2},$$

which is $G$ at $t=0$ and, at $t=\tau$, equals $\sqrt G$ up to
$-0.056\,x^6$. Covariance maximisation chooses $t=t^*$, between
$0.5\,\tau$ and $0.8\,\tau$ depending on $f_x\tau$ (review, Fig. 6), and
so it moves the cospectral TF from $G$ towards $\sqrt G$. The two
statements "$|H|^2$ is the cospectral TF of a first-order system" and
"$|H|^2$ over-corrects a covariance-maximised flux" are both true; the
first carries the fixed-lag premise and the second is what happens when
the premise is not met.

**FluxIT carried the conclusion without the premise.** No derivation
exists in `docs/`, in `DESIGN.md`, in the manuscript or in git history.
The only statement is the docstring of the function the correction calls,
introduced with the Fratini et al. 2012 implementation (commit `0076417`):

`src/fluxit/steps/flux/transfer_functions.py:599-601`
```
    This is the magnitude-squared response of a first-order low-pass
    filter.  It applies identically to both power spectra and cospectra
    (when the quadrature spectrum Q ≈ 0).
```

The caveat it states ($Q\approx0$) is the **atmospheric** phase. The
**filter** phase, and the lag that decides how much of it survives, is not
mentioned. `DESIGN.md` writes the correction factor with a generic
low-pass TF and does not say which form is applied
(`docs/DESIGN.md:657-660`: "$T_{\text{LP}}(f)$ is the combined low-pass
transfer function (sensor response, path averaging, tube attenuation,
separation)").

The one place in the code that models the filter phase knows the
mechanism exactly — `src/fluxit/steps/flux/transfer_functions.py:634-638`:
```
    When cross-covariance maximization is used for time-lag correction,
    the low-pass filter induces an additional lag t_lpf ≈ 0.63τ that
    gets removed alongside the physical transport delay.  This over-
    compensation distorts the measured cospectrum.  H_p captures this
    distortion.
```
— but, as below, it is reachable only from an opt-in fit, and its result
never reaches the correction integral.

## What FluxIT does today

Quotes are verbatim, line numbers as of the commit that filed this note (2026-09-12).

### 1. Transfer-function estimation

When this was written the ratio fitted was the **power-spectral** ratio gas/sonic T
by default, cospectra only on opt-in. Since fluxit-189 a project that names no
`tf_source` fits the cospectra, and since fluxit-214 that one constant,
`DEFAULT_TF_SOURCE = 'csa'`, is also the configuration's own default; an
assessment file that records no `tf_source` is refused, to be made again. The
field then read:
```
    # TF source: 'psa' (power spectral, Phase A) or 'csa' (cospectral)
    tf_source: str = 'psa'
    # Fitting method: 'h' (Phase A) or 'h_hp' (Peltola Method 4)
    # 'h_hp' is forced when tf_source='csa'.
    fitting_method: str = 'h'
```
and (`spectral_assessment.py:488-495`):
```
    # PSA: use autospectra.  CSA: use cospectra (normalized by covariance).
    use_csa = config.tf_source == 'csa'
    if use_csa:
        gas_spec_col = column_map.get(f'Co_w_{gas}')
        ref_spec_col = column_map.get('Co_w_Ts')
    else:
        gas_spec_col = column_map.get(f'S_{gas}')
        ref_spec_col = column_map.get('S_Ts')
```

The model is the **Lorentzian**, fitted to the power-spectral ratio with a
white-noise term — the default `psa_a21` denoising, Aslan et al. 2021
(`spectral_assessment.py:1658-1660`):
```
    def model(f_arr, Fn, fc, b):
        H2 = 1.0 / (1.0 + (f_arr / fc) ** 2)
        return Fn * ref_long * H2 + f_arr * b
```
(`spectral_assessment.py:183`: `hf_noise_method: str = 'psa_a21'`.)

Frequency range and classes (`spectral_assessment.py:79-90`):
```
    # Per-species fit range overrides; keyed by lowercase species name.
    # Missing species fall back to default_fit_range.
    fit_range: dict = field(default_factory=dict)
    default_fit_range: tuple = (0.005, 2.0)

    # Classification
    # Sorbing species (H2O, NH3): by RH class (9 bins: 10-90%).
    # Non-sorbing species (CO2, CH4, N2O, ...): by month group or user-defined map.
    # Default: all months in a single class (matches EP's sa_co2_g1_start=1, g1_stop=12).
    # To classify per-month, use {m: m for m in range(1, 13)}.
    rh_bins: list = field(default_factory=lambda: list(range(10, 100, 10)))
    month_class_map: dict = field(default_factory=lambda: {m: 0 for m in range(1, 13)})
```
There are **no wind-speed and no stability classes** in the TF fit; those
enter only the Ibrom parametric model. Ensemble minimum per class
(`spectral_assessment.py:132`): `min_samples_per_class: int = 20`. For H₂O
the class cut-offs are collapsed into $f_c(\mathrm{RH})=\exp(A\,\mathrm{RH}^2+B\,\mathrm{RH}+C)$
and evaluated at each run's RH.

A cospectral ensemble keeps only half-hours with $\overline{w'T_s'} > 0$
(`CSA_REF_SIGN`: the reference cospectrum's S/N is best in convection) whose
gas covariance has the gas's dominant sign (Peltola et al. 2021: average
cospectra of one sign only); each is divided by its own signed FFT
covariance. Since fluxit-168 (2026-11-18) the dominant sign is voted among
the candidates only (`_dominant_flux_sign`): half-hours with
$\overline{w'T_s'} > 0$ at or above the `low_H` gate and a gas covariance
above the `low_flux` gate, in the static and the rolling path alike. Before,
the whole record voted. On station long the nights' respiration (1712 + against
1208 −) won, and the CO₂ class was built from the 33 daytime emission
half-hours instead of the daytime uptake (332 + against 1036 −). Their
$w'T_s'$ cospectra hold 3–8× less of their covariance between 0.07 and 1 Hz
than $w'\mathrm{CO_2}'$ does, which the fit read as $F_n$ = 2.8–3.1 with a
cut-off above the fit band. Under the candidates' vote the class holds 467
half-hours: $F_n$ = 1.03–1.04 and $f_c$ = 1.81–1.86 Hz
(`docs/evidence/2026-11-18-csa-flux-sign-vote.md`).

The opt-in cospectral fit is Peltola's Method 4, $HH_p$ with $\tau$ and
$t_{lpf}$ free (`spectral_assessment._fit_iir_h_hp`), with no noise term
(a cospectrum has no white-noise floor) and $t$ free in sign over
$[-10, 10]$ s. Since fluxit-166 (2026-11-18) it does not descend from one
guess. Below the cut-off $HH_p \approx 1-(2\pi f)^2(\tau^2-\tau t+t^2/2)$,
so the low frequencies fix one combination of $\tau$ and $t$ (a valley),
and $HH_p \approx \cos(2\pi f(t-\tau))$ makes $t$ and $2\tau-t$ fit alike
(its mirror); only the band near the cut-off separates them. The fit:

1. a grid in $(\log\tau, t)$ with $F_n$ profiled out in closed form finds
   the global basin;
2. $\tau$ is seeded from the power-spectral fit of the same gas and class
   (a second accumulation pass on the power spectra, `_psa_tau_seeds`),
   which knows no lag and so pins $\tau$ independently of $t$; the lowest
   local minima of the $t$ profile at that $\tau$ are further starts;
3. every start is polished by bounded least squares with $\tau$ free, and
   again with $\tau$ held at the seed;
4. the minima within $\Delta\chi^2 = 3.84$ (95 %, one parameter) of the
   lowest cannot be told apart by the ensemble: a held one is preferred
   (the power spectrum's $\tau$ stands until the cospectrum rejects it, as
   sensor separation makes it do), then the smallest $|t|$ (of a mirror
   pair, the smaller correction to the pipeline's own lag).

`tests/test_hhp_fit.py` recovers $\tau$ to 0.1 % and $t$ to 1 ms without
noise for $\tau$ from 0.1 to 3 s and $t$ of both signs (the old fit
returned $t_{lpf} = 0$ in 11 of the 12 cases with $t > 0$ and
$\tau \ge 0.3$ s, with $\tau$ 19–41 % low), and within
15 % and 0.08 s at 10 % noise per FFT line. $f_c = 1/(2\pi\tau)$ and
$t_{lpf}$ both reach the correction (fluxit-165).

### 2. Transfer-function application

The direct (Fratini et al. 2012) branch multiplies **$G$, unrooted**, into the
**half-hour's own measured $w'T_s'$ cospectrum**
(`src/fluxit/steps/flux/spectral_corrections.py:829-839`):
```
    H2 = tf_iir_empirical(f, fc)

    # Log-space integration
    ln_f = np.log(f)
    d_ln_f = np.diff(ln_f)

    co_mid = 0.5 * (co[:-1] + co[1:])
    H2_mid = 0.5 * (H2[:-1] + H2[1:])

    integral_ideal = float(np.sum(co_mid * d_ln_f))
    integral_attenuated = float(np.sum(H2_mid * co_mid * d_ln_f))
```
where `tf_iir_empirical` returns `1.0 / (1.0 + (f / fc) ** 2)`
(`transfer_functions.py:622`). The cospectrum is the untapered full-length
`CoFull_*` column of the run's row in the reduction's `spectra.parquet`
(`spectral_corrections.py:1488`: `cofull_col = cofull_col_name(co_wTs_col)`),
optionally deconvolved from the sonic's own response when
`in_situ.deconvolve_w_ts` is set. With `tf_source = 'csa'` the same line
applies $G$ with $f_c=1/(2\pi\tau)$ from the $HH_p$ fit: $t_{lpf}$ is fitted
and dropped.

Runs whose direct factor is out of bounds or whose Level-0 flux is small
take the **Ibrom parametric branch** (`spectral_corrections.py:1090-1100`):
```
                low_reason = _fratini12_low_flux(cv, td, w_key, ts_key, gas_col,
                                                 gas_key, form, sa_config)
                if low_reason:
                    logger.debug("in_situ: %s low Level-0 flux (%s); using "
                                 "Ibrom.", gas_col, low_reason)
                    use_ibrom = True
                    reason = low_reason

            if use_ibrom:
                bpcf = _ibrom_bpcf(fc, U, zL, sa_result)
                path = "ibrom"
```
with `return m.c1 * U / (m.c2 + fc) + 1.0` (`spectral_corrections.py:1442`).
Its $c_1$, $c_2$ are fitted to $w'T_s'$ covariances degraded by the
**amplitude** TF, $\sqrt G$ (`src/fluxit/onboard_products.py:897-900`):
```
    out: dict[str, float] = {"degH_undeg": float(P.sum())}
    for i, fco in enumerate(DEGRADED_H_FCO):
        iir = 1.0 / np.sqrt(1.0 + (freqs / fco) ** 2)
        out[f"degH_{i}"] = float(np.sum(P * iir))
```

The analytic `moncrieff97` branch (no fitted TF) multiplies the component
amplitude TFs into a Kaimal model cospectrum, e.g. the analyser's
dynamic response `1.0 / np.sqrt(1.0 + (2.0 * np.pi * f * tau) ** 2)`
(`transfer_functions.py:35`) at `spectral_corrections.py:353`
(`TF *= tf_dynamic_response(f, ga_tau)`). The sonic fluxes (H, τ) square the
sonic TF (`spectral_corrections.py:319`: `return _integrate_bpcf(f, Co, sonic_TF ** 2)`):
$w$ and $T_s$ pass through the same filter, the phases cancel, and $|h|^2$
is exact there at any lag, because no lag is applied between them.

### 3. Time lag

Per gas, the process phase applies the user's `raw.compensate_timelag`
(default `none`; `src/fluxit/steps/raw/compensate_timelag.py:684`); the
reduction pins covariance maximisation (`src/fluxit/reduce.py:229`:
`"raw.compensate_timelag": "covmax",`). The covmax windows are EddyPro's
fixed rules (`compensate_timelag.py:236-245`):
```
        min_s = -sep_s * 2.0 - safety
        max_s = sep_s * 2.0 + safety
    elif is_sticky:
        # Closed-path sticky species (H2O): wide window (mult=10)
        min_s = max(0.0, nominal_s - 2.0)
        max_s = nominal_s + 10.0 * nominal_s + safety
    else:
        # Closed-path passive gases (CO2, CH4, ...): moderate window (mult=2)
        min_s = max(0.0, nominal_s - 2.0)
        max_s = nominal_s + 2.0 * nominal_s + safety
```
A peak on the window edge falls back to the nominal lag
(`compensate_timelag.py:519-524`):
```
    if optimal_lag == lag_min or optimal_lag == lag_max:
        logger.debug(
            "covmax lag %d at window edge [%d, %d]; falling back to nominal %d.",
            optimal_lag, lag_min, lag_max, nominal,
        )
        return nominal, "default"
```
So within one covmax run set the applied lag is a **mixture**: maximised on
most runs, nominal on the edge-fallback runs.

RH-class defaults for H₂O: none until 2026-09-12; `raw.compensate_timelag
= optimized` now searches inside the window `fluxit assess timelag` found
for the gas and the run's RH class, and falls back to that class's median
(`docs/design/timelag-optimisation.md`). The same change added lag
inheritance between gases of one analyser (`inherit_from`).

The applied lag and its origin are recorded **since 2026-09-12**: per slot
in the reduction summary as `timelag_{actual,applied,nominal,min,max,method}_<VID>`
(recipe v7; `reduce.py:285-286`:
`qc_raw = {k: v for k, v in res.raw.items()` / `if k.startswith("qc.") or k.startswith("TIMELAG_")}`),
and per slot in the process output as `{SPECIES}_TLAG_USED`, `_TLAG_METHOD`
(`covmax`, `default`, `constant`, `optimized`, `optimized_default`,
`inherited`, …), `_TLAG_CLASS`, `_TLAG_DONOR`, `_TLAG_DEF`. Before that
date the reduction snapshot kept only `qc.*` and the process output only the
binary `_TLAG_DEF`. Since 2026-11-09 the process output also says how each
lag was decided, `_TLAG_DECISION` (`found`, `edge_<source>`,
`nocov_<source>`, `donor`, …; `docs/CONFIG.md`, *Timelag compensation*),
so a `_TLAG_ACTUAL` on a window edge or at a fallback is no longer read as
a measured peak; the reduction summary does not carry it.

### 4. Stored (co)spectra

The reduction computes spectra and cospectra from the frame its own covmax
step aligned (`reduce.py:275`:
`cfg_onb, md, d, res = compensate_timelag_driver(cfg_onb, md, d, res)`,
then `compute_slot_spectra(` at `reduce.py:486` on the returned frame). The
process phase aligns with the user's method
(`src/fluxit/run.py:1754`: `cfg, md, d, res = compensate_timelag_driver(cfg, md, d, res)`).
**The two lags are the same only if the process phase also runs covmax,
and even then not necessarily** — the reduction pins its own despiking,
interpolation, rotation and QC recipe. Two consequences follow from what
is fitted and what is multiplied:

* the default power-spectral fit is **lag-independent** (a shift does not
  change a power spectrum), so $G$ is the same whatever lag either phase
  used;
* the cospectrum the correction multiplies is $w'T_s'$, which no gas lag
  touches; the gas lag enters only through the flux the factor is applied
  to.

The reduction-vs-process mismatch matters for the opt-in cospectral fit,
whose ratios carry the reduction's lags.

### 5. Mixed conventions

Yes, both, exactly as in EddyPro 7.0.9 (Fratini direct branch
`bpcf_aux_subs.f90:365`, $G$; Ibrom degraded covariances
`degraded_covariances.f90:68`, $\sqrt G$): FluxIT inherited it. The direct
branch applies $G$ (`spectral_corrections.py:829`, above); the Ibrom branch
is fitted with $\sqrt G$ (`onboard_products.py:899`, above). A switch
between the two exists and is dead (`spectral_assessment.py:207-209`):
```
    # Degradation TF: 'amplitude' = |H(f)| = 1/sqrt(1+(f/fc)²)  (EP default),
    #                  'power'     = |H(f)|² = 1/(1+(f/fc)²)     (physically correct).
    ibrom_degradation_tf: str = 'amplitude'
```
It is parsed from the config (`run.py:2403`) and read only by
`compute_degraded_covariance`, which only tests call; the live
`compute_degraded_covariances` hardcodes the amplitude form. The comment's
"physically correct" for `'power'` is the fixed-lag statement above.

### 6. Classification

| gas | branch | lag applied to the flux | TF fitted to | TF applied | cell of the table | consistent |
|---|---|---|---|---|---|---|
| CO₂ (closed path) | direct | covmax, peak inside window | $G$, power spectra, one class | $G$ × run's $w'T_s'$ | covmax × RC → $\approx\sqrt G$ | **no** (over-corrects) |
| CO₂ | direct | covmax edge fallback (nominal), or `constant` | same | $G$ | nominal × RC → $G$ | only if the nominal lag *is* the air transit time |
| CO₂ | direct | `optimized` (peak inside assessed window) | same | $G$ | covmax × RC | **no** |
| CO₂ | direct | `optimized_default` (assessed median) | same | $G$ | borrowed/class default: $\Delta+\bar t^*$ → $\approx\sqrt G$ | **no** |
| CH₄/N₂O on CO₂'s analyser | direct | `inherited` (CO₂'s maximised lag) | $G$, power spectra | $G$ | borrowed: $\Delta+t^*_{CO_2}$ → $\approx\sqrt G$ when the cells' $\tau$ match | **no** |
| H₂O (closed path) | direct | covmax, peak inside window | $G(f_c(\mathrm{RH}))$, power spectra, RH classes | $G$ | covmax × RC-type → $\approx\sqrt G$; sorption → empirical only | **no** |
| H₂O | direct | nominal (fallback or `constant`) | same | $G$ | nominal × RC → $G$; but H₂O's sorption delay moves with RH, so nominal ≠ $\Delta$ | no |
| any | direct, `tf_source = csa` | covmax (the reduction's) | $HH_p$ on cospectra ($\tau$, $t_{lpf}$) | $G(1/2\pi\tau)$, $t_{lpf}$ dropped | covmax × RC | **no** — the fit has $t^*$, the application discards it |
| any | Ibrom parametric | any | $c_1,c_2$ from $\sqrt G$-degraded $w'T_s'$ | parametric factor ≈ $\sqrt G$ convention | covmax × RC → $\approx\sqrt G$; nominal → $G$ | yes under covmax; **no** under nominal |
| any | `vitale_pw` / `vitale_pwb` | pre-whitened CCF peak, ±10 s, no nominal | $G$ | $G$ | borrowed-type: $t_{applied}-\Delta$ unconstrained | **no** in general |
| H, τ | analytic | none between $w$ and $T_s$ | none | sonic TF² | same filter on both variables | yes |

### 7. Ambiguities in the code, stated rather than resolved

1. **Two lags within a run set.** Covmax applies the maximised lag on most
   runs and the nominal on edge-fallback runs; the direct branch applies
   $G$ to both. It is consistent with the second population and not with
   the first.
2. **Two lags across phases.** The reduction's covmax and the process
   phase's method are independent; nothing checks them against each other.
3. **Two TF paths in the assessment, one of which cannot reach the
   correction.** The $HH_p$ fit's $t_{lpf}$ is stored and never used.
4. **Two branches with opposite conventions on one record.** A run that
   drops from the direct branch to the Ibrom branch (small flux, factor out
   of bounds) changes from $G$ to a $\sqrt G$-built factor; under covmax
   the Ibrom runs are the more consistent ones.
5. **Dead code on the path.** `ibrom_degradation_tf` (above) and
   `_fit_iir_linear` (`spectral_assessment.py:1688`; `fit_iir_tf` routes
   `'linear'` to `_fit_iir_no_noise`).

## What follows

For the ICOS-like set-up — LI-7200, 0.73 m line, H₂O at RH > 80 %
($f_c\approx0.1$ Hz), $(z-d)/U$ = 1–3 s, covariance-maximised lags — the
direct branch's $G$ over-corrects the H₂O flux by **+7.7 % at
$(z-d)/U$ = 3 s to +16.8 % at 1 s**, and at $f_c$ = 0.2 Hz by +10.5 % at
1 s; CO₂ ($f_c\approx2$ Hz) by +1.3 % at 1 s and +0.1 % at 7 s. $\sqrt G$
with the same $f_c$ under-corrects by −1.4 % to −4.0 % (H₂O) and −0.2 %
(CO₂). (Review, Table 3, read, not recomputed: RC filter, unstable
cospectrum; stable cospectra move every case to larger $f_x\tau$, i.e.
larger biases.)

**A nominal lag is not the safe option it looks like.** The review's
Table 4 (its 2026-09-12 revision, Section 3.6) puts numbers on the whole
grid for one RC channel: with the nominal lag exactly equal to the air
transit time, $G$ is exact and $\sqrt G$ is 11.4 % low for H₂O at
$f_c$ = 0.2 Hz; with the nominal lag 0.3 s short -- a filter ageing, a flow
below set point -- $G$ is 14.4 % low and $\sqrt G$ 24.2 % low, worse than
anything covariance maximisation does. A lag borrowed from a fast channel
(FluxIT's `inherited`) sits between: $G$ +2.8 %, $\sqrt G$ −8.9 %. Only a
cospectral ratio fitted under the flux's own lag procedure is right in every
regime (0.0 % in all four rows).

The bias is not uniform in the record. It is zero on the runs whose lag
fell back to the nominal, full on the runs whose lag was maximised, and
it changes sign of convention on the runs that take the Ibrom branch — so
the H₂O series carries a run-to-run discontinuity that follows the lag
procedure's outcome and the flux magnitude, not the atmosphere. Its size
scales with $f_x\tau$, so it grows with humidity, line age and proximity
to the surface.

Which transfer function is right for a run is decided by that run's lag
and its origin; since 2026-09-12 both are recorded per run in the
reduction summary and in the output. The power-spectral $f_c$ is unbiased
whatever the lag (the fit never sees a phase), so the estimation side is
sound; the inconsistency is entirely on the application side. The
cospectral fit already implemented recovers the lag-induced shift and
would remove the question if its result reached the integral and its
cospectra carried the flux's own lags. Wind speed and stability are not
TF classes today; $t^*/\tau$ depends on $f_x\tau$, i.e. on $U/(z-d)$ and
stability, so any per-run treatment of $t^*$ needs them.

EddyPro ≥ 5.2 applies the same $G$ to the same covariance-maximised fluxes,
so FluxIT's parity with EddyPro on H₂O is parity in this over-correction.

## The routes, when the time comes

Nothing here is scheduled. The audit was deliberately stopped before any
numerical change (user decision, 2026-09-12), and this section exists so that
the decision can be taken later from the note alone rather than re-derived.
Read it with Section 3.6 and Table 4 of the review; the rest of this note is
the FluxIT-specific evidence the routes are weighed against.

**The decision is one decision.** Which closed form multiplies the cospectrum
follows from which lag the flux was computed with. Choosing a transfer
function without fixing the lag procedure, or the reverse, re-creates exactly
the inconsistency the audit found. Any route below is therefore a pair.

### What is already in place

These were built for other reasons and each removes work from the routes:

- **The lag and its origin are recorded per run** (`_TLAG`, `_TLAG_METHOD`,
  `_TLAG_CLASS`, `_TLAG_DONOR`, since 2026-09-12) in the reduction summary
  and in the output. The review's "Bookkeeping" requirement is met; a
  per-run choice of transfer function has the input it needs.
- **The cospectral fit exists.** `_fit_iir_h_hp`
  (`steps/flux/spectral_assessment.py`, reached through `fit_iir_tf`)
  fits $H\,H_p(\tau, t_{lpf})$ to the cospectral ratio, seeded from the
  power-spectral $\tau$ and searched over the $(\tau, t)$ surface (§1,
  fluxit-166). Its $t_{lpf}$ reaches the correction integral (fluxit-165).
- **The reduction stores cospectra per slot**, so re-classing an ensemble
  costs a re-assessment, not a re-read of raw data.
- **The lag axis of those cospectra is free** (recipe v9, 2026-09-12). The
  reduction also stores the quadrature spectrum `Q_<x>_<y>`, so
  `fluxit.xspectra.relag_cospectrum` gives the cospectrum the pair would
  have had under any other lag, from the store, without reprocessing:
  $\mathrm{Co}_T = \mathrm{Co}\cos(2\pi fT) - Q\sin(2\pi fT)$. This is
  the single largest change to the routes below, because every one of them
  assumed the cospectra were stuck with the reduction's lag method. Since
  fluxit-165 (2026-11-18) a cospectral fit (`tf_source = csa`) calls it:
  `timelag_io.pipeline_lags` seeks each half-hour's pipeline lag again in
  the stored cross-correlations (none, constant, covmax, optimized; the
  others are named and keep the reduction's lags),
  `spectral_assessment.relag_to_pipeline` rotates every w'gas' cospectrum
  to it before the class ensembles, leaving out by name a half-hour more
  than `MAX_RELAG_S` = 1 s away, without a quadrature or without a lag, and
  the fitted $t_{lpf}$ reaches the correction integral
  (`spectral_corrections._fitted_t_lpf`). A sorbing gas's half-hour reads the
  $t_{lpf}$ of the RH class holding its classing RH or, where the fc(RH)
  endpoint guard pooled that class, of the class it was pooled into, whose
  ensemble holds its half-hours: the assessment records the pooling
  (`SpectralAssessmentResult.pooled_classes`, written to the JSON) since
  fluxit-169; before, a pooled class's half-hours found no fit and took the
  plain cut-off. The mathematics, the store's conventions, the
  procedure and the error budget are in
  `../teaching/relagging-cospectra.md`, whose worked example
  recovers both $\Lambda_{t^*}$ and $G$ from one stored product.
- **Coherence and cross-spectral phase are computable from the store**, from
  the same pair of arrays plus the power spectra. The phase is where a
  frequency-dependent delay is visible at all, which is the one thing no
  choice of lag can represent
  (`../evidence/2026-09-12-cross-spectral-products.md`).
- **The time-lag assessment produces per-gas, per-RH-class windows and
  medians** (`steps/flux/timelag_assessment.py`), which is the class-default
  machinery the low-SNR gases need.

### Route A — keep covariance maximisation, apply $\sqrt{G}$

Multiply the cospectrum by $\sqrt{G}$ wherever the run's lag came from
maximisation, keep $G$ where it came from the nominal lag, and let
`_TLAG_METHOD` decide per run.

- **Effort: small.** One branch at the application site, driven by a column
  that already exists. No new fit, no new assessment product.
- **Effect: the right order of magnitude, not exact.** Removes the +7.7 to
  +16.8 % H₂O over-correction and leaves −1.4 to −4.0 % the other way
  (Table 3), because $\Lambda_{t^*}\approx\sqrt G$ holds below $f_c$ and not
  above. Table 4 R3 makes the same point: $\sqrt G$ is −2.2 % where $G$ is
  +10.5 %.
- **Cost:** deliberate divergence from EddyPro ≥ 5.2 on every closed-path
  gas. The parity tests move by the amounts above and the difference becomes
  an entry in EP_DIFFERENCES rather than a bug.
- **Risk:** the per-run branch makes the correction depend on a lag-method
  label, so a run set with mixed origins carries two conventions by design.
  That is honest but it must be visible in the output, not implicit.

### Route B — estimate the transfer function from cospectra under the flux's own lag

The review's recommendation. Fit the class-averaged cospectral ratio with
$t$ free, weight residuals by cospectral energy, apply the fitted ratio
directly.

- **The published recommendation this route follows** (added 2026-10-08):
  Faurès, A., Fratini, G., Nicolini, G., Papale, D., Sabbatini, S., and
  Heinesch, B.: Spectral versus co-spectral correction of eddy-covariance
  fluxes: a multi-site assessment across the ICOS network, Atmos. Meas.
  Tech., 19, 6037–6074, https://doi.org/10.5194/amt-19-6037-2026, 2026. Over
  one year at 38 ICOS stations with the enclosed-path setup they suggest
  prioritising the co-spectral approach — the sensor separation is carried
  empirically, no denoising is needed, and spectral similarity held for the
  cospectra where it failed for the gas spectra, H₂O at high RH in
  particular — and their CF integral uses the square root of the transfer
  function for both routes (Fratini et al. 2012 for spectra, Peltola et al.
  2021 for cospectra). They classify by wind speed, stability and, for
  H₂O, RH, with a look-up table of CFs per class — the wind-speed and
  stability classes this note flags as missing (§6, and *Risk* below).
- **Effort: moderate, and the expensive half is already built.** Feeding the
  fit cospectra that carry the flux's own lag does *not* require
  reprocessing, and since 2026-09-12 it does not require new storage either:
  the reduction keeps $Q$ beside $\mathrm{Co}$ (recipe v9) and
  `fluxit.xspectra.relag_cospectrum` performs the rotation. Accuracy through
  the stored, Welch-segmented product: **~1 % of the cospectral peak and
  0.3 % of the band integral at a 1 s lag difference, a tenth of that at the
  0.1 s scale real differences live on**; the rotation is exact frequency by
  frequency, and segmentation is what costs the rest, because a shift moves
  the segment boundaries
  (`../evidence/2026-09-12-relagging-cospectra.md`,
  `tests/test_xspectra.py`). It frees the lag axis only: a processing phase
  that also differs in rotation, detrending, despiking or interpolation
  changes the cross-spectrum itself, and no rotation recovers that. The
  call site in `assess` and $t_{lpf}$ in the correction integral are built
  (fluxit-165, above). The fit collapsed to $t_{lpf} = 0$ on DE-Sor,
  DE-Geb and BE-Dor: $\tau$ started at 0.1 s whatever the gas (BE-Dor's
  H₂O $\tau$ is 1–2 s), it carried the PSA noise term $f\cdot b$, which
  has no counterpart in a cospectrum, and $t_{lpf}$ was bounded to
  $[0, 10]$ where the review fits $t$ unconstrained in sign. On synthetic
  data without noise, with $t > 0$ and $\tau \ge 0.3$ s, it returned exactly 0
  in 11 of 12 cases (0.046 s for a true 0.189 s in the twelfth).
  fluxit-166 replaced it (§1): power-spectral seed, a grid over the
  $(\tau, t)$ surface with several starts in $t$, no noise term, $t$ free
  in sign, and a stated rule for the valley and its mirror.
- **Effect: exact in all four regimes of Table 4** (0.0 % in every row), and
  it absorbs a wrong nominal lag, which no power-spectral route can see.
- **Cost:** a second transfer-function product to store, classify and
  validate, and an ensemble long enough for cospectra to converge (two
  weeks in Nemitz et al. 2018). It also ends comparability with EddyPro's
  in-situ numbers.
- **Risk:** classes multiply — RH for H₂O, wind speed, wind direction where
  separation is asymmetric — and each class needs enough runs. Under-filled
  classes are the failure mode to guard, not the fit.
- **What no route can fix by choosing a lag.** Sorption makes water's delay
  a function of frequency, and a single shift cannot represent that whatever
  procedure picks it: covariance maximisation returns a weighted compromise
  over the flux-carrying band, which is a summary of something that varies,
  not a wrong answer to a well-posed question. The dispersion belongs in the
  transfer function's phase, which is the argument for fitting $H H_p$ with
  $t$ free rather than for hunting a better lag. The stored cross-spectrum
  keeps that phase, so it is now measurable: on BE-Dor the H₂O phase slope
  gives 0.43 s below 0.2 Hz against 0.28 s above it, with 2° residuals,
  while the sonic pair gives zero in both bands as a control. That fall is
  also what a first-order channel does on its own, so attributing it needs
  the forms fitted against each other in RH classes — the review's open
  question, now a query rather than a campaign.

### Route C — fixed nominal lag with $G$

The internally consistent version of what the code does today: stop
maximising, apply the nominal lag, keep $G$.

- **Effort: small in code, large in metadata.** The nominal lag must be
  right to a small fraction of $1/(2\pi f_x)$ per run, which means tracking
  flow rate and line condition over the record.
- **Effect:** exact when the nominal lag equals the air transit time
  (Table 4 R1), and −14.4 % when it is 0.3 s short (R2). At a short tower
  that is about 5 % of the flux per 0.1 s of lag error.
- **Cost:** it cannot work for H₂O in a tube at all, because sorption makes
  the delay frequency- and RH-dependent, so H₂O would still need Route B.
- **Risk:** the failure mode is invisible in the data. This is the review's
  argument for maximisation, and the reason Route C is documented here
  rather than recommended.

### Route D — correct the diffusive component only (the mass-fraction partition)

Kowalski, Serrano-Ortiz, Miranda-García & Fratini (2021, *Boundary-Layer
Meteorology*, "Disentangling turbulent gas diffusion from non-diffusive
transport in the boundary layer") argue from linear-momentum conservation
that the scalar whose gradient drives diffusion is the **mass fraction**
$f_c=\rho_c/\rho$, and split the net flux into

$$F_c = \underbrace{w_s\,\bar\rho_c}_{\text{non-diffusive}}
      + \underbrace{\bar\rho\,\overline{w''f_c''}}_{\text{diffusive}},$$

with $w_s=E/\bar\rho$ the Stefan velocity forced by evaporation, $w''=w-w_s$,
and the double primes taken about density-weighted means. The **net** flux is
the one FluxIT already reports: their Fig. 2 gives a slope of 1.0013 and an
$R^2$ of 1.000 against the traditional calculation over a year, and annual
carbon differs by 2 gC m⁻² in 209.

**Why it belongs in this note.** Their Section 7.2 states that similarity, and
therefore any cospectral transfer function, applies to the *diffusive* flux and
not to the net flux or to the density terms; and that cospectral similarity
should be expected between temperature and the **mass fraction**, not the
mixing ratio or the density. That is the same question this note is about,
asked one level up: Routes A to C ask which closed form multiplies the
cospectrum, and this asks which quantity it multiplies at all, and which
quantity the ratio is formed from in the first place.

- **Effect on the reported flux: none while the partition is uncorrected,
  and non-zero as soon as the correction is applied per component.** The two
  decompositions sum to the same uncorrected number, so
  $$\Delta F_{net} = (CF-1)\,\bigl(F_{c,\mathrm{diff}} - F_{c,\mathrm{turb}}^{\,\mathrm{trad}}\bigr),$$
  which is the correction's own size times the amount the partition moves.
  At Padul the partition moved the turbulent flux by ~10 % in early summer
  and by ~100 % in late April, so a correction of a few per cent on CO₂ moves
  the net by a few tenths of a per cent in summer and by a few per cent in the
  seasons where the non-diffusive term dominates.
- **A second coupling that does not exist today.** $w_s$ is built from the
  evaporation rate, which is itself spectrally corrected, so correcting the
  water flux propagates into the *non-diffusive* transport of every other gas.
  Water and CO₂ stop being separable at the correction step.
- **Sequencing.** The partition can land additively and change nothing: two
  extra columns whose sum is the flux already reported. Applying the
  correction to the diffusive component alone is a separate, flux-changing
  decision and belongs with the routes above, under the same rule — EddyPro
  parity is not the criterion, and the move needs an EP_DIFFERENCES entry.
- **Where it cannot be computed.** The reconstruction needs water vapour at
  high frequency in the same air as the gas, plus a pressure: an open path has
  that, a closed path measures in a cell at its own temperature and pressure
  while the density in the equations is ambient. A closed-path site must be
  declined, not approximated.

### What would settle the open parts

- **Whether the $HH_p$ fit converges once seeded properly — it does**
  (fluxit-166, `../evidence/2026-11-18-hhp-fit-on-stations.md`).
  On BE-Dor and station long every H₂O RH class has a sharp minimum in $t$:
  $+0.30$ to $+1.32$ s under covmax ($t/\tau$ = 0.40–0.49), $-0.08$ to
  $-0.20$ s under `none`, at a lower cost than the old fit in every class.
  Long's CO₂ ($f_c$ 3.5 Hz, above the 2 Hz fit band) stays near 0 by the
  mirror tie, which is a flat valley and not a bound. Route B's fit is
  available as built. What it applies, the factors and fluxes, is the next
  step (fluxit-167).
- **Whether the RC phase is adequate for enclosed-path H₂O.** The
  cross-spectral phase between sonic temperature and H₂O, class-averaged by
  RH, against $-\arctan(f/f_c) + 2\pi f t^*$. The reduction stores what this
  needs, and since recipe v9 it stores the phase itself: `Co` and `Q` give
  it directly, and `fluxit.xspectra.delay_from_phase` reports both the slope
  and the residual that says whether "a delay" describes the pair at all.
  The ensemble must be conditioned — averaged across a sign change the
  cross-spectrum cancels. A sorption "slump" in the residuals decides between a
  two-parameter shape and an empirical ratio.
- **How much of the record each lag origin covers.** The share of runs on
  the maximised lag, the nominal fallback and the Ibrom branch, per gas and
  per site, is a query against the summary now that the origin is a column.
  It converts every percentage above into a flux-series bias.

### How any change would be verified

- **The synthetic regression the review asks for** (its Section 3.3 case: a
  filtered scalar, a covariance-maximised lag, a known flux) belongs in
  `tests/` before the first numerical change, not after. It is the only
  check that does not depend on a reference implementation which shares the
  convention under audit.
- **The three e2e sites** (DE-Sor, DE-Geb, BE-Dor) give the sign and size of
  the move on real records; the expected direction is H₂O flux down by the
  Table 3 amounts and CO₂ essentially unmoved.
- **EddyPro parity is not the criterion here** and must not be used as one:
  EddyPro ≥ 5.2 applies $G$ to covariance-maximised fluxes, so a correct
  change moves FluxIT away from it by construction. The parity tables need
  an EP_DIFFERENCES entry, not a fix.

