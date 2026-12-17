# Can we hear a conserved difference from outside?

## Story Emerging from the Data

**With clean instruments we could. The guarantee failed once we allowed the planned measurement error.**

We nudged the hands and listened for a turn. On a separate copy, we felt how strongly a clock pulled back. The pull told us roughly how fast the connections were changing. Dividing the turn by that speed gave a close estimate of the difference in travel time that we previously saw only inside the simulation.

The long waits exposed a limit. A small reply after a clockwise turn and a small reply after a counterclockwise turn could both be reported as silence. The pull was the same in each history. At that point any reader relying on those measurements has to be wrong about at least one history.

With finer instruments the conflicting readings separated in this collection. Our simple rule still missed some cases. That gap leaves room for a better reader. And when we let a later visit change the record, even the clean estimate described the present well while missing the original trace. Reading the current state and reconstructing its past are different tasks.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U10.** [Protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Interactive comparison](../../../results/geometry_of_number/offset_probe/comparison.html) · [Report](../../../results/geometry_of_number/offset_probe/run/report.json) · [Replay](REPLAY.md).

### What the observer knew

**PRELIMINARY / EXPLORATORY.** On a 16-site XOR table, we wrote signed visits on a known triangle, resetting the hands after each visit while directed strengths kept adapting. Initial strengths were 0.72 and 1.32. Waits were 2, 26, 58, 90, 122, 158 and 206 sixteenths, all new. Each combination included 4 signed pairs, 4 solitary histories and silence. The two frozen controls retained no directional trace. The lattice, the address and the rate law were supplied. No parameters were fitted.

**HYPOTHESIS · Locked approximation.** On separate copies after the final reset, the transverse readout y measures the sum of forward minus backward strengths around the triangle. The restoring readout z is a weighted mean of local strengths. Set f(k) = I₁(k)/I₀(k) − k/4. The estimate y/f(z) uses the same speed for all 3 opposed pairs. Only the evaluator sees the individual bonds, integrating 1/f between each reverse and forward value and summing to get H. We estimate a signed sum, not individual weights. A visit can move H. [Quiet interval theorem](../quiet_flow_proof/README.md).

### An external reading and its limits

**PRELIMINARY / EXPLORATORY · Primary FAIL.** The criterion was at most 10% relative error for every early-only history and every allowed error in each scalar. Counts below are histories guaranteed by the locked estimator. The primary column has 26 witnessed misses and 2 unresolved bounds for the early-only test. Zero guaranteed cases does not mean all readings were inaccurate.

| Target at final reset | ±0.001 primary | ±0.0001 secondary | Clean | Worst clean error |
|---|---:|---:|---:|---:|
| Early visit alone | 0/28 | 24/28 | 28/28 | 0.3033% |
| Late visit alone | 0/28 | 12/28 | 28/28 | 0.8471% |
| Both visits, current H | 6/56 | 46/56 | 56/56 | 1.0598% |
| Both visits, original H | 0/56 | 0/56 | 0/56 | 73.21% |

**PRELIMINARY / EXPLORATORY · Controls.** For early-only clean readings the outside tap had 0.5625% worst error, the hidden mean 0.5291% and fixed units y/f(1) 83.90%. The local rule narrowly beat the outside formula on the clean metric, while their protected counts tied at every precision. The fixed scale protected 8/28 clean, 6/28 at finer precision and 0/28 at primary precision. Silent histories had zero clean estimate. In the early-only panel the raw response changed by up to 0.005864 while H changed by at most 2.59 × 10⁻¹³. In the active panel H moved by up to 0.03149. The retrospective miss concerns this rule applied without undoing the second visit. It does not prove irreversible erasure.

**PROVEN (Lean 4) · [Observation bound](../offset_bound/README.md).** If different histories can give the same report, their acceptable answer intervals must overlap. For a scalar target this is also sufficient on a specified family. The smallest possible worst-case relative error for nonzero targets is the maximum of |a−b|/(|a|+|b|) over overlapping pairs. This is an existence result for a reader given the whole family. It is distinct from the error of the fixed formula.

**PRELIMINARY / EXPLORATORY · Information limit.** Rows 112 and 113 at the stronger start and wait 158/16 produced y ≈ ±0.00090709, the same z and H ≈ ±0.01665376. Both can report y = 0 at primary precision. Even the ideal reader needs a 100% relative tolerance. With tenfold finer instruments the early-only boxes are disjoint in (y,z). Using y alone still forces at least 46.78% error. The locked rule missed 4 cases at that precision, so the predeclared full-panel gain over any y-only reader failed. Disjointness on these finite schedules cannot establish accuracy between them.

### Verification

**PRELIMINARY / EXPLORATORY.** Across both resolutions, maximum quiet drift was below 1.03 × 10⁻¹². Refinement changed y by less than 1.22 × 10⁻⁷, z by less than 4.45 × 10⁻⁸ and the final H by less than 1.38 × 10⁻⁶. Verdicts, protected counts and oracle feasibility were stable. All 26 development and regression tests passed in both Python modes. The 40 deterministic files including the manifest replayed byte for byte. An independent reviewer recomputed the targets by adaptive quadrature.

- Lock `3597983804e310050a3d8bc1edd7df1f2ddc7d73`, raw commit `3d2d367d068485bd0003d2dca52a84d93724575b`.
- Pre-run bundle SHA-256 `d257fe9baa83757e7338bb54cc1d5d7a5261b94425bd946bc4f0e5e0fa9f1f10`.
- [Raw receipt list](../../../results/geometry_of_number/offset_probe/run/receipts.sha256) SHA-256 `3cc272ed7e9be53246b2df73b016baeb1ec1373e7e587d717a29741efaec776b`.
- [Results manifest](../../../results/geometry_of_number/offset_probe/SHA256SUMS) SHA-256 `ec44a3beb5d042cdf5c6c86becfcf0f0c4a6756d5af429606b904d4d7a10d264`.
