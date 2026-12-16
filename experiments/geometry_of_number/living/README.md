# What a silent multiplication table can tell us

## Story Emerging from the Data

We wanted to know whether identical positions mean that every distinction is gone. We gave each anonymous symbol a clock and connected clocks according to some of their multiplication facts. We hid the questions before building the connections. Then we set every hand straight up.

A photograph gave us no way to choose an answer. We nudged each hand separately, always starting over, and recorded which way the others moved. **With enough facts in the wiring, the movements revealed every missing product we asked about.** Looking only at how well the hands agreed missed the effect. A small turn to the left and the same turn to the right can look equally good.

The moving connections seemed to help when we supplied fewer facts. Then we let fixed connections pull for longer. They made exactly the same choices. Around this quiet starting point, the changing strengths set the pace. The arithmetic came from the relationships we had supplied and the way we read the movements.

Something else happened when we scattered the hands at random. In every case that remained unsettled by our deadline, at least one connection had become very weak. We want to intervene early and see whether supporting a weakening connection changes the outcome. That would help separate a cause of unfinished agreement from a symptom of it.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-G1 and R-H1.** The preregistered instrument, dense recovery and free-start balance checks passed. [Protocol](PROTOCOL.md) · [Free starts](FREE.md) · [Interactive comparison](../../../results/geometry_of_number/living/comparison.html) · [All decisions](../../../results/geometry_of_number/living/run/report.json). These are descriptive results on finite tables. Masks reuse products, budgets are nested and repeated starts reuse questions.

### What the observer was given

**PRELIMINARY / EXPLORATORY.** Each visible row supplied an operand pair, its result and a signed composition rule. The solver saw no prime identities, exponents, numeric order or test labels. A separate observer made a bank of cloned interventions, one per site and sign at each amplitude, reading all signed angles in a common frame. The response matrix P has one row per observed site and one column per nudged site. For a hidden pair (a,b) the observer chose the candidate c minimizing ‖Pₐ + Pᵦ − P_c‖. Ties were misses. This is an external measurement with a supplied additive decoder. It does not establish spontaneous discovery of multiplication, prime directions, magnitude or memory.

**PRELIMINARY / EXPLORATORY.** Each exponent box had 6 masks, each with the same number of questions. The locked decision at time 6 required at least 80% correct and a lead of at least 20 percentage points over counts, shuffled outputs and the first derivative of cosine separately in each dense box. Both passed. Totals below count query instances. The silent state and first-order cosine each gave zero hits and ties throughout. Higher orders of cosine remain open.

| Sites · facts · questions | Living | Fixed | Equal pull | Double strength | Linear | Shuffled | Role counts | Forced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 26 · 52 · 144 | 144 | 144 | 144 | 144 | 144 | 5 | 15 | 144 |
| 35 · 70 · 192 | 192 | 192 | 192 | 192 | 192 | 13 | 11 | 192 |
| 26 · 22 · 144 | 40 | 27 | 40 | 45 | 40 | 1 | 7 | 63 |
| 35 · 31 · 192 | 47 | 27 | 47 | 52 | 47 | 7 | 5 | 102 |

**ALGEBRAIC IDENTITY.** At alignment the changing part of a strength multiplies a zero sine in the first variation of phase. With identical strengths on the quiet trajectory, the linear response is exp(−τ BᵀB), for signed incidence B and accumulated quiet strength τ. A fixed unit-strength control run for time τ has that same linear response. At large τ it tends to the projector onto the real additive solutions of Bx = 0. The last column counts unique zero-residual answers there, subject to the [numerical tolerances](PROTOCOL.md). The linear column instead predicts the finite-delay response, which need not yet be near the projector.

**PRELIMINARY / EXPLORATORY · Timing.** At t = 6, τ ≈ 9.812. The live and equal-pull matrices differed by at most 3.58 × 10⁻⁸ over all test panels and delays. Their decisions agreed everywhere, including ties. The fixed double-strength control reached perfect dense recovery by t = 2. Thus the sparse lead over fixed unit strengths at the same time gives no evidence for selective adaptation.

**PRELIMINARY / EXPLORATORY · Post hoc.** Of 165 sparse questions forced by the visible equations, 86 were recovered by t = 6. Just 1 of the other 171 was right. Thus sparse failures include both information missing from the additive constraints and information still unread at this delay. [Per-mask decomposition](../../../results/geometry_of_number/living/diagnostic.json).

### What happened away from agreement

**PRELIMINARY / EXPLORATORY · Secondary diagnostic.** Cycles of periods 3, 5 and 6 each contributed 64 random starts. Classification at t = 24 means proximity within 10⁻⁵ in chord distance to a known exact assignment. Full cycles distinguish every site. Short cycles merge some sites. Collapse merges them all. Unresolved means outside those neighborhoods at this deadline. No claim about infinite-time convergence follows.

| Arm · 192 starts each | Full | Short | Collapsed | Unresolved | Square correct | Tied | Wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| Living | 94 | 30 | 51 | 17 | 97 | 91 | 4 |
| Fixed unit | 104 | 33 | 55 | 0 | 104 | 88 | 0 |
| Fixed double | 104 | 33 | 55 | 0 | 104 | 88 | 0 |
| Living shuffled | 0 | 0 | 67 | 125 | 7 | 119 | 66 |

**ALGEBRAIC IDENTITY.** Counting ordered output occurrences identifies the single omitted square on every intact cycle. Also, an exact multiplicative phase shift preserves true product scores. Under invariant uniform starts and equivariant evolution, distinct exact assignments have equal probability conditional on reaching their neighborhoods. The free trials cannot establish a learned preference for differentiation.

**PRELIMINARY / EXPLORATORY · Post hoc.** The weakest final bond was below 0.050 in all 17 unresolved living trials and above 2.02 in all 175 resolved trials. For 16 of 17 unresolved trials its agreement was negative. Capital increased from the start by at least 5.39 even in that unresolved group. We selected the weakest row at the end. That choice cannot support a prospective or causal claim. [All draws and checkpoints](../../../results/geometry_of_number/living/bonds.json) · [Calculation](bonds.py).

**HYPOTHESIS · Next intervention.** On fresh matched starts, identify a weak row using only an early checkpoint. Fork identical states. Support that row, support a different row for matched work, or continue untouched. Allow the same additional time and compare resolution and useful distinctions separately, tracking the intervention's capital change. If only the clock matters, the targeted intervention should offer no specific benefit. A later history test must separately show that a response follows swapped connections after visible activity is matched.

### Checks and limits

**PROVEN (Lean 4) under stated premises.** Foundation delivery `e8c700f5854039655f18c672d0daee133d08f711` supplies the continuous product gradient and ascent balance, including `Foundation.GeometryOfNumber.product_ascent_nonneg`. See the [proof map](../../../docs/geometry_of_number/LEAN.md). This supplies no numerical accuracy or selection theorem.

**PRELIMINARY / EXPLORATORY.** Symmetry discrepancies were at most 6.49 × 10⁻¹⁴. The normalized finite-difference rate discrepancy stayed below 1.25 × 10⁻⁹ and step refinement changed the symmetry trials by less than 3.89 × 10⁻⁶. The power chain returned the predicted (1,2,3)/14 first column. The complete three-cycle suppressed the response by t = 12. Removing the wrap rows left a direction that could respond. [Calibration](../../../results/geometry_of_number/living/run/calibration.json).

**PRELIMINARY / EXPLORATORY · Reproducibility.** All 22 tests passed in ordinary and optimized Python. Independent executions of the locked source with and without optimization reproduced all 38 run files byte for byte, including 34 raw NPZ archives. [Pre-run review](REVIEW.md) · [Independent rescoring](POST_RUN_REVIEW.md) · [Replay](REPLAY.md) · [Checksums](../../../results/geometry_of_number/living/SHA256SUMS).

- Locked source `0c680292c3684c0cf10a601342514d3959166d01` · pre-run SHA-256 `d529a8852b3d83655e131d8d5f94f31108a1fdf16eb3f34be32744f5273c1f79`
- Raw results `600a10479e7b4716597d8ee58977498957fd306e` · report SHA-256 `4068f47f0634352943ae2502ddc274ce908bf661de56c354e7e3d465b95ca5c3`
- Full results manifest SHA-256 `2539124ca9d09f24e748a47d6f53a9b89c30c90a703a6c577164645c147fa4be`
