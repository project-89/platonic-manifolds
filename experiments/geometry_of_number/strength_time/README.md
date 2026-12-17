# Does the reading still work when the clocks start differently?

## Story Emerging from the Data

We hoped that feeling how firmly a clock pulls back would help us interpret a record of earlier turns, even when the clocks began with unfamiliar connections. **The advantage disappeared.** Asking a clock outside the writing sites worked equally well. So did repeating the directional reading or being told how long the system waited, when we counted conditions in which every history was safe to read.

The first visit left a larger trace when the connections began weaker. The difference was already there when the visit ended. It survived a longer rest, even when we arranged for silent clocks to finish at the same strength. A rule trained on a single starting condition can mistake an unusually large first trace for a second visit that reinforced it.

Looking inside the simulation suggested a way forward. Think of a connection's strength as a position along a route. Some parts go faster than others. Measure the distance between connections in travel time and their separation stays fixed during rest, even as the visible gap shrinks. Our reader could only see combined movements. The next test is whether a practical measurement can recover that timing information.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U9.** [Protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Replay and data dictionary](REPLAY.md) · [Full scores](../../../results/geometry_of_number/strength_time/run/report.json) · [Interactive results](../../../results/geometry_of_number/strength_time/comparison.html).

### A locked rule at new starts

**PRELIMINARY / EXPLORATORY · Transfer failed.** The [R-U8](../second_probe/README.md) reader observes the signed directional response y on a specified triangle and the restoring strength z at its first site on a second copy. Sign gives the first turn. Magnitude above the old cutoff T(z) suggests reinforcement. No new fitting. Positions reset after each visit while the directed strengths continue adapting, including during rest. The old calibration came from unit starts. We crossed starts 0.8147911027445008, 1 and 1.2054167671886933 with 9 fresh delays. The predeclared test uses only the changed starts. The 3 equivalent cues and 4 signed histories per condition are deterministic checks.

**PRELIMINARY / EXPLORATORY · Changed starts.** A complete condition requires all 12 histories correct under every allowed error of ±0.001 per normalized reading. The ceiling is the most complete conditions any reader could achieve with hindsight on this panel, given its observations and error bounds. A correct answer at zero error is called clean. A stable wrong answer earns no credit.

| Observation alongside y | Complete / 18 | Robust / 216 | Clean / 216 | Ceiling / 18 |
|---|---:|---:|---:|---:|
| Restoring strength at the cue | 3 | 126 | 150 | 6 |
| Restoring strength outside the writing sites | 3 | 126 | 150 | 6 |
| Actual mean strength, privileged | 3 | 126 | 150 | 6 |
| Exact wait, privileged | 3 | 126 | 138 | 7 |
| Repeat y | 3 | 126 | 162 | 5 |
| Equalized mean, local | 2 | 120 | 156 | 5 |
| Equalized mean, outside | 2 | 120 | 150 | 5 |

**PRELIMINARY / EXPLORATORY.** The local rule needed to beat both repetition and the exact-wait rule. It tied on both complete conditions and robust histories. Even the local ceiling fell below the clock ceiling. For example, histories 25 and 216 have different labels at the same cue and overlapping local error rectangles. A different threshold alone cannot separate all such pairs. The initial directional reading still requires the writing address. The second tap outside the writing sites is on the same connected lattice.

**PRELIMINARY / EXPLORATORY · Reference.** The original start contributed 5/9 complete conditions with the local rule and 3/9 with repetition, respectively 60 and 72 robust histories out of 108. Pooled counts were 8/27 and 186/324 for local, outside, mean and exact wait, versus 6/27 and 198/324 for repetition. The local, outside, mean and separate-write sum rules agreed on every guess and stability flag across 324 histories. Other equal totals can conceal different choices. Changing the donor of z cyclically across starts gave 3/18 and 126/216 on changed starts. This finite result does not identify the second tap as a pure clock.

**PROVEN (Lean 4) · [Snapshot theorem](../strength_time_proof/README.md).** Adding a common shift to all strengths leaves y unchanged and translates z equally. Matching each history to the same mean preserves the overlap graph regardless of the common target. The locked cutoff can still move. A second result bounds how far a cutoff can move between sites given its slope bound.

**PRELIMINARY / EXPLORATORY.** The equalized readings used a shift to mean 2 at readout with no additional settling. On natural snapshots the largest calibration slope, 0.004440191 rounded up, times the site difference stayed below the local slack for 126/126 robust correct changed-start cases. The corresponding check passed for 120/120 equalized cases. This sufficient condition explains the transfer of protected decisions to the outside probe. [Independent check](QUIET_REVIEW.md).

### A timing difference that survives rest

**PRELIMINARY / EXPLORATORY · Matched controls.** The starting strengths are one unit of silent motion apart. At each of 7 interior reference waits, give the weaker start one extra unit and the stronger one unit less. Silent endpoints then agree within 4.45 × 10⁻¹⁶ at primary resolution. After writing, actual means span 0.000181–0.000363. The silence match alone does not fix the written state. [Explore the solitary visits](../../../results/geometry_of_number/strength_time/quiet.html).

**PRELIMINARY / EXPLORATORY · Post hoc.** At waits 70/16, 54/16 and 38/16 respectively, the positive early-only responses were 0.0070271, 0.0050194 and 0.0036317. Positive late-only responses all read 0.0015520. Across cues, resolutions and matched triples, the early-only weak/strong ratio was 1.93407–1.93585 despite the longer wait. The late-only span stayed below 8.89 × 10⁻¹⁶. These comparisons use separate histories. They do not isolate the effect of a second active write.

**PROVEN (Lean 4) · [Conditional time coordinate](../quiet_flow_proof/README.md).** If K′ = f(K) with nonzero rate and A′ = 1/f along the quiet trajectory, A(K) advances at unit speed. Equal numbers of forward and reverse terms cancel the time shift exactly. The sensitivity of a differentiable endpoint map is the ratio of endpoint to starting rates under the stated neighborhood hypotheses. Special-function properties and the simulator's conformance remain outside the proof.

**PRELIMINARY / EXPLORATORY · Post hoc.** At reset the proposed rate is f(K) = I₁(K)/I₀(K) − K/4. [Reanalysis](quiet.py) reads individual bonds and integrates 1/f directly between each opposed pair around a triangle. In 162 early-only records including refinement, maximum drift of the sum from the first reset through the wait and silent return was 2.27 × 10⁻¹³. The largest 16 versus 32 point quadrature difference was 2.09 × 10⁻¹⁷ or less. Scaling the first raw reading by the rate ratio at the two mean strengths predicted the final reading within 0.708% relative error here. Neither discrepancy is a general bound. [Rows](../../../results/geometry_of_number/strength_time/quiet.json) · [Independent verification](QUIET_REVIEW.md).

**HYPOTHESIS.** Try recovering an offset from permitted noisy probes on fresh starts, with an equal-cost raw reading control, exact silent controls and active second visits. Near a standstill, dividing by the rate may amplify small errors enough to defeat the proposed benefit. The offset above needs hidden individual strengths. No observable or indefinite memory follows from its conservation.

### Reproduction

**PRELIMINARY / EXPLORATORY.** All 22 tests passed in ordinary and optimized modes. Both integration resolutions agreed on decisions, robustness and conflicts. Maximum discrepancies were below 8.0 × 10⁻⁸ for bonds and 9.8 × 10⁻⁸ for readings. All 68 deterministic files including 65 array archives matched a second run byte for byte. Timing files are separate.

- Source lock `8afac84dabb08f2dce0a3fde77116cecde031c30`, raw commit `47f4e5c4950c0e666bab1664fac6252cde45b924`.
- Pre-run bundle SHA-256 `3e2eb66149c3e20f58bdf4c9796e9063045ce52e9674a2421cd7bfc92997da65`.
- [Raw manifest](../../../results/geometry_of_number/strength_time/run/receipts.sha256) SHA-256 `c46e08083aa2761de6166a86f93248c57db05a93382d0c769602641c59b92030`.
- [Full results manifest](../../../results/geometry_of_number/strength_time/SHA256SUMS) SHA-256 `02c74a7a02054c2ffd960c88329d43ee6a68dc7fec202c9f20c8df353eca9dcc`.
