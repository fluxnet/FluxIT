# A planar fit that is continuous in wind direction — design note

Status: **implemented 2026-09-22**, the same day it was proposed, as
`sectors = continuous` (D16 of [`planar-fit.md`](planar-fit.md);
`planar_fit_detection.fit_harmonics`, `tangent_plane`; the tilt step's
`_rotate_continuous`; `tests/test_planar_fit_continuous.py`). Measured on twenty
stations in `../evidence/2026-09-22-planar-fit-continuous.md`.
The model and the application below are what was built; the recommendation
section is kept as the record of why.

## Why

Every sector-wise planar fit has a discontinuity at each boundary: two slots a
degree apart in wind direction are rotated with different planes, and the
fluxes step. Detected sectors (D15) put fewer boundaries in better places; they
do not remove the step. Ross and Grant (2015) published a "continuous planar
fit" (CPF) for complex, forested terrain in which the tilt angle is fitted as
a continuous function of wind direction. The paper was read in full on
2026-09-22, after the fit below was built; the section *Against Ross and
Grant* says where the two agree and differ.

## The model, in this module's terms

A rigidly tilted sonic in a planar flow sees `w = b0 + b1 u + b2 v`, which
unrolled against the wind's azimuth `ψ` is a first harmonic scaled by the wind
speed `U`:

`w = b0 + U · g(ψ)`,  `g(ψ) = b1 cos ψ + b2 sin ψ`.

`g` is the tangent of the pitch the flow shows from direction `ψ`
(`docs/teaching/tilt-correction.html`, Figure 4). The continuous fit lets `g`
have more harmonics:

`g(ψ) = a0 + Σ_{k=1..K} (a_k cos kψ + c_k sin kψ)`.

- It is linear in the coefficients (design columns `U cos kψ`, `U sin kψ`), so
  it is the same least squares, the same robust screening and the same
  residual diagnostics (D9) as today.
- **`K = 1` with `a0 = 0` is the planar fit exactly** (`a1 = b1`, `c1 = b2`):
  the models are nested, and the planar fit is the first harmonic.
- `a0` is a pitch that does not depend on direction: a cone. No rigid tilt
  produces one; a sonic on a hill top or a self-distorting head does.
- `K` is chosen by the effective-sample BIC of D11, two parameters a harmonic,
  and so is the cone, in or out. On the twenty stations the data chose
  `K = 1` to `3` and never more, with five allowed, and the cone at fourteen
  of them: small where the plane is stable in time, large (2.5–2.7°) where
  the first report found it wandering. A mean `w` that changes with the
  season is what a direction model can only express as a pitch common to
  every direction: a large cone is read with the wander diagnostic of D14,
  not as terrain.

## What the tilt step would apply

The surface `w = F(u, v) = b0 + U g(ψ)` is homogeneous of degree one in
`(u, v)`, and its tangent plane at a slot's mean wind has the slopes

`b1(ψ) = g cos ψ − g′ sin ψ`,  `b2(ψ) = g sin ψ + g′ cos ψ`.

The slot is rotated with the ordinary planar-fit matrix of *that* plane
(`plane_rotation(b1(ψ), b2(ψ))`), then yawed. For `K = 1` the slopes are
constant and nothing changes. The pitch comes from `g`, the roll from `g′`,
and differentiation multiplies the `k`-th harmonic's noise by `k`: the roll is
the fragile half, which is a second reason to keep `K` small and chosen by the
data.

This is the larger change the brief anticipated: the assessment file carries
coefficients per period instead of (or beside) planes per sector, and the tilt
step evaluates a function of the slot's direction instead of looking a sector
up. It is contained: `PeriodResult` gains a `harmonics` field, the tilt step
one branch, `ROTATION_PLANAR_FIT_SECTOR` stays empty.

## Against Ross and Grant (2015), read in full

**The geometry is the same.** Their frame at a wind direction θ is spanned
by the unit vector along the mean wind, `î = (cos θ cos φ, sin θ cos φ,
sin φ)`, and `dî/dθ`, the tangent to the surface that vector sweeps as the
direction turns (their eqs. 1–3, after Paw U et al. 2000). With `g = tan φ`
that plane contains `î` and the azimuthal derivative of the surface
`w = U g(ψ)`; a two-line check shows `dî/dθ = −tan φ φ′ î + cos φ t` with
`t = (−sin ψ, cos ψ, sec²φ φ′)` the surface's own azimuthal tangent, so both
planes hold the same two vectors and their normal `k̂ = î × ĵ` is the
tangent plane's normal of this note. What the tilt step applies is therefore
their rotation.

**The estimation differs, in four places, each deliberate here:**

| | Ross and Grant | This module |
|---|---|---|
| What is fitted | the tilt angle `φ(θ)` of each slot, obtained "as in the DR method", as a Fourier series in θ by nonlinear least squares (their eq. 4) | `w` itself, linear in `U cos kψ`, `U sin kψ`: the tangent of the pitch, each slot weighted by its wind speed |
| The first harmonic | "essentially reduces to the standard PF" (a series in the angle is not a plane) | is the planar fit exactly, bit for bit at the tilt step |
| The offset `b0` | none: "unlike the PF method, it does not offer an estimate of the instrument offset in vertical velocity", stated as a disadvantage | kept; the cone `a0 U` and the offset `b0` are told apart by their dependence on wind speed (their `a0` carries both) |
| The order `N` | chosen by hand: `N = 4`, "the first few terms dominated", `N = 8` "introduced spurious wiggles … where there were directions with a sparsity of data" | by the effective-sample BIC, with the cone in or out; one to three on twenty stations with five allowed |
| Spurious slots | a running median of φ over 21 slots sorted by direction, ±10° | iterative trimming on the full harmonic design (`robust = true`) |

**What they found that this note leans on:** a kink in φ at the direction of
a dense canopy edge that sectors render as a discontinuity and the CPF
smoothly; the CPF fitted on half the data moved less than the sector fit,
which failed to converge in a sparse sector ("all the data is used to fit each
coefficient"); fluxes closer to the double rotation with the CPF than with
the PF or the sectors, `v′w′` the most sensitive; and a warning that the fit
may depend on stability, wind speed and leaf state, which is the wander of
D14 seen from the direction side. Their comparison is momentum and heat
only, over six weeks of one campaign.

## Against sectors

| | Sectors (equal or detected) | Continuous |
|---|---|---|
| At a boundary | fluxes step | nothing: there are none |
| Coefficients | 3 per sector | 2 per harmonic, plus `b0` |
| A sharp edge (forest edge, a building's wake) | one boundary | Gibbs ripple, or a high `K` and a noisy roll |
| Sparse directions | merged into a neighbour (D15) | interpolated by the harmonics, unconstrained where no wind blows |
| Parity with EddyPro | yes, with `equal` | none |
| The residual and its yardstick (D9) | per sector | per period |

## Recommendation (as made before it was built)

Build it, second: `sectors = continuous`, `harmonics_max` (default 3),
selection by the BIC of D11, evidence per harmonic (what the BIC would lose
without it, its amplitude in degrees). About a hundred lines in
`planar_fit_detection.py`, twenty in the tilt step, and the test bed exists:
the twenty stations of
`../evidence/2026-09-22-planar-fit-detection.md`,
with the pooled residual scale of the detected sectors as the number to beat
and FR-Lqu and DE-Geb, where twelve sectors still beat three, as the cases
that will show whether a smooth function is enough. Not before D10 is decided:
the periods are the larger effect on the fluxes (8–9 % of DE-Geb's cumulative
CO₂ flux), the sectors the smaller.

## Reference

Ross, A.N., Grant, E.R. (2015). A new continuous planar fit method for
calculating fluxes in complex, forested terrain. *Atmos. Sci. Lett.* 16,
445–452, doi:10.1002/asl.580. *Read in full 2026-09-22.*
