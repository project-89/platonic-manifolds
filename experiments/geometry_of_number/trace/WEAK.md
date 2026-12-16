# Can a weakening connection keep a table from settling?

## Story Emerging from the Data

In the earlier study, every table still unsettled at the deadline had a very
weak connection. We found the connection by looking at the end. We still
don't know whether it helped cause the delay or simply weakened because its
clocks could never agree.

This time we pick the weakest connection early. We copy the whole table,
strengthen that connection in one copy and leave another alone. In the
remaining copies we strengthen a different connection. We can match how much
we turn up the strength, or how much that change immediately costs the system.
The question is whether **where we help** matters.

We count both starts that settle only with help and starts that the same help
disrupts. Then we wait longer to see whether the advantage lasts. Settling
can mean every clock points the same way, so we also ask how often they keep
all their distinctions. Even a perfect answer to the missing question would
tell us little here. Simply counting how often each answer appears solves it.

## Technical Details & Receipts

**HYPOTHESIS · Prospective intervention.** This is a descriptive test of a
one-time change in coupling on finite cyclic tables. It follows the
[earlier observation](../living/README.md), [free-start design](../living/FREE.md)
and [flow protocol](../living/PROTOCOL.md). See [weak.py](weak.py) and
[test_weak.py](test_weak.py). The prior observation sets the question only.
No previous trajectories enter this comparison.

### Starts and selection

**HYPOTHESIS.** Use period and seed pairs (3, 95103), (5, 95105) and
(6, 95106). For each, take the anonymous key, visible rows and withheld
square from `free._inputs`. All unordered multiplication facts modulo the
period, represented by addition of residues, are visible except the square
of residue 1. Retain the same table for every draw at that period. Discard
the helper's phases and shuffled table. Use NumPy `default_rng([seed, 1])`
for 256 fresh uniform phase vectors on [−π, π), all initial strengths 1.
Separately draw one uniform offset from 1 through m−1, for m visible rows,
using `default_rng([seed, 2])` before any evolution. No redraws.

Evolve to t = 2 with living couplings. Choose the minimum K in visible row
order, breaking exact ties by first occurrence. Add the offset modulo m for
the other row. Distinct rows may exert identical phase forces when roles
cancel. Retain them. The **primary group** consists of all draws whose chosen
minimum is below 1 and whose agreement cos(Bθ) on that row is negative at
this instant. These choices use no final states, withheld product or key.
Follow every draw, including the remainder, to both deadlines.

### Physics and one-time interventions

**PROVEN (Lean 4) under premises.** The [reference proof map](../../../docs/geometry_of_number/LEAN.md)
covers the autonomous product gradient and ascent balance. In dimensionless
model time each visible row of B has signed roles +a +b −c, counting repeated
roles. For phase angles θ in radians, δ = Bθ and positive K per row, use
R(K) = I₁(K)/I₀(K), U(K) = ∫₁ᴷ 2s/(8R(s)) ds and F = Σ[K cos δ − U(K)].
The live flow is θ̇ = −Bᵀ(K sin δ), K̇ = η(R(K) cos δ − 2K/8) with η = 1.
Between interventions, Ḟ = ‖θ̇‖² + Σ ηR(K)(cos δ − U′(K))².
The proof leaves the simulation accuracy and intervention benefit open.

**HYPOTHESIS.** At t = 2 copy the same θ and K to four live branches.
Change only the specified strength once, with no further drive.

| Branch | Change |
|---|---|
| `live` | None |
| `target` | Add 1.5 to the weakest row |
| `other` | Add 1.5 to the random other row |
| `matched` | Support that same other row for equal signed instantaneous change in F when the target jump is negative. Otherwise repeat `other` and flag the fallback. |
| `fixed1` | Separate static calibration from the same t = 0 phases, η = 0 and K = 1 throughout |

**ALGEBRAIC IDENTITY.** At fixed phase a support amount h on row e changes
F by h cos δₑ − [U(Kₑ + h) − U(Kₑ)]. This is strictly negative in the
primary group because agreement is negative and U increases. For any
negative requested change the other row starts above it at h = 0 and can
reach it by positive support as maintenance eventually dominates. Bisect
a checked bracket [0, 16] for 50 steps. This needs opposite signs at the
ends even if capital rises first. The amount can be larger than 1.5.
A positive jump can be unattainable on the other row. Report fallback
counts explicitly. The all-start `matched` column mixes both rules.
The primary group has no fallbacks. Equal jump matches a change in this
functional only. It says nothing about actuator energy, later integrated
pull or equality of instantaneous phase velocities.

### Numerical checks and endpoints

**HYPOTHESIS.** Use `study.evolve` and `flow` with the original float64 RK4
and maintenance quadrature, doubling the [original step frequency](../living/PROTOCOL.md)
for all arms. Retain phases, strengths, accumulated mean strength, steps,
capital and autonomous rates at t = 0, 2 before and after each live change,
24 and 48. Save each live jump separately. Require finite traces, positive
strengths, nonnegative rates, autonomous checkpoint changes ≥ −1e−9 and
absolute jump mismatch < 1e−10 on matched starts. Check split reconstruction,
common fork states and unassisted continuity. No tuning or exclusion on
failure.

**PRELIMINARY / EXPLORATORY · Development only.** On 8 starts of period 7,
seed 13, the original and doubled frequencies differed by up to 2.29 × 10⁻⁵
in strength. Doubling again from the chosen frequency gave differences
below 1.10 × 10⁻⁶ in angle, 1.43 × 10⁻⁶ in strength and 4.51 × 10⁻⁶ in F.
The regression requires each ≤ 10⁻⁵, unchanged row choices, risk and match
flags, and identical settlement and held answers. It also checks independent
integration of the two costs and replay of the target in reversed order.
A separate period 4, seed 17 fixture covers an empty primary group.
These checks supply no uniform error bound.

**HYPOTHESIS · Decision.** At both deadlines use the original
`free._classify` and `free._choice`. Resolved means every site lies within
10⁻⁵ complex chord distance of the same exact character assignment.
Full order distinguishes every site, shorter order merges some, and
collapse merges all. Count everything else as unresolved at that time.
For the held square, ties within 10⁻⁹ count as misses. Also report visible
mean agreement and agreement on the originally selected row. Average over
rows within start then over starts. There is no infinite-time claim.

For each live comparator (`live`, `other`, `matched`) a rescue means only
`target` resolved in the pair. Harm is the converse. Net is rescues minus
harms. **The primary descriptive criterion is strictly positive net against
each comparator at t = 24, pooled by start over the primary group.** A tie,
reversal or empty group fails to show this lead. A persistent lead requires
the same criterion again at t = 48. This concerns aggregate counts at both
times. Report both horizons, all-start and per-period counts, losses and
full-order differences regardless of the decision. Fixed-unit results give
a timing baseline with a different history. No population test or preference
for differentiation follows.

**ALGEBRAIC IDENTITY · Count shortcut.** Weight each visible nonsquare row
twice and each square once. Each output has exactly p ordered representations
in the complete period-p table. The single deficit identifies the answer,
which the scorer verifies independently. The choice scores give no evidence
for learned multiplication.
