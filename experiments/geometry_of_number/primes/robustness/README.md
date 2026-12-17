# When a correct count gets rejected

## Story Emerging from the Data

How much blur can a clock reading tolerate before it loses the ingredients in a product? **The reader stopped reporting reliable counts while it could still identify the ingredients.** Even at the strongest blur we tried, it still knew how many ingredients there were whenever enough clues were present.

The first trouble was surprisingly specific. When the reader combined the pieces to check an answer, the result no longer lined up closely enough with the noisy measurement. In nearly every missed case at that point, the reader had already rounded to exactly the right counts. It rejected them. With much stronger blur, even rounding could go wrong.

Fixed connections worked just as well. Where too many clues were missing from the start, perfect measurements could not rescue this reader. The next useful test is whether checking a rejected guess against the visible multiplication rules can rescue correct answers while still catching wrong ones.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P2.** **PASS** for the preregistered order of losses and rejection explanation. **HONEST NULL** for living advantage. [Protocol](PROTOCOL.md) · [Interactive measurements](../../../../results/geometry_of_number/primes/robustness/precision.html) · [Full sweep](../../../../results/geometry_of_number/primes/robustness/sweep/report.json) · [Pre-run review](REVIEW.md) · [Independent audit](POST_RUN_REVIEW.md) · [Replay](REPLAY.md).

### The precision budget

**PRELIMINARY / EXPLORATORY.** Keep the [R-P1](../README.md) table, surviving clues, kicks and final signed turns fixed. Each of the 24 masked panels gets 3 fresh error pairs held fixed as their scale increases. At each positive level that gives 72 paired readings per arm. Clean readings are counted once per panel. The noise scale σ is the standard deviation of a single phase reading in microradians, before differencing ±.02 rad kicks. Divide σ in µrad by 200 to express it as a percentage of the kick.

The locked criterion needs ≥90% exact readings at the sampled point and at all lower sampled levels. On the masked panels, **accepted counts held through 50 µrad** (0.25% of the kick), and **generator identities held through 90 µrad** (0.45%). The retained dimension was correct throughout the sweep through 320 µrad (1.6%). These are finite grid brackets for this reader. The first occasional count miss already occurred at 40 µrad.

| Masked living · σ (µrad) | Correct dimension | Exact set | Exact counts after rounding only | Exact accepted counts |
|---:|---:|---:|---:|---:|
| 0 | 24/24 | 24/24 | 24/24 | 24/24 |
| 20 | 72/72 | 72/72 | 72/72 | 72/72 |
| 40 | 72/72 | 72/72 | 72/72 | 70/72 |
| 50 | 72/72 | 72/72 | 72/72 | 66/72 |
| 60 | 72/72 | 71/72 | 71/72 | 59/72 |
| 90 | 72/72 | 66/72 | 66/72 | 35/72 |
| 100 | 72/72 | 60/72 | 60/72 | 27/72 |
| 180 | 72/72 | 28/72 | 27/72 | 1/72 |
| 200 | 72/72 | 26/72 | 25/72 | 0/72 |
| 320 | 72/72 | 18/72 | 13/72 | 0/72 |

All table scores require the right generator sites and every count under a single consistent column permutation. Rejected rows lose credit. The rounding-only diagnostic leaves the same reader in place up to the final confidence checks. Scores can rise again, as generator recovery did from 69/72 at 70 µrad to 70/72 at 80 µrad.

### Why the first losses occurred

**PRELIMINARY / EXPLORATORY.** At 60 µrad, the first level below 90% for whole accepted tables, overlapping direction groups prevented the reader from choosing generators in 1 of 13 failures. The other **12 of 13** had the entire table right after rounding. Only the relative reconstruction check failed. Across 1,344 sites, the missing generator set cost 15 rows, and the other misses were 38 rejected rows. The remaining 1,291 rows were accepted and correct.

**Post-run illustration.** In [panel 1612012](../../../../results/geometry_of_number/primes/robustness/sweep/1612012.json.gz), path 1, slot 2, the inferred axes were slots 11 and 13. At 50 µrad the estimates (1.087, 2.038) rounded to the true counts (1, 2). The mismatch after rebuilding the response was 4.22%. At 60 µrad the estimates (1.105, 2.046) still rounded correctly, but the mismatch reached 5.057%, just above the 5% acceptance limit.

**ALGEBRAIC IDENTITY · Conditional diagnostic.** Let X be the retained chart, G the square matrix of correctly identified unit rows, E the true counts in their order, C = X G⁻¹ and R = X − E G. Then C − E = R G⁻¹. Each row's maximum coefficient error is bounded by ‖Rᵢ‖₂ / σmin(G). A bound strictly below .5 guarantees correct rounding. This uses the hidden key after prediction. It is an explanation of the measured errors, with no guarantee for unseen noise or unknown generators.

**PRELIMINARY / EXPLORATORY · Post-run numerical check of that bound.** For those 38 rejections the largest bound was .29343 and the largest measured coefficient error was .18515 or less. All were inside the rounding cell. The residual relative to the row length ranged from 5.001% to 8.317%. Short chart rows can exceed a fractional tolerance even with small count errors. [Computation](margins.py) · [Per-row margins](../../../../results/geometry_of_number/primes/robustness/margins.json).

Across all positive masked levels, only rows with the correct rank, correct units and an available solve enter this conditional check. Of 15,112 such rows, 13,423 were accepted, all correct. Of the 1,689 rejected, 1,652 would round correctly and 37 would round incorrectly. This is a real cost to discarding the checks. Wrong axes and abstentions remain failures in the unconditional scores.

### What the comparison arms tell us

**PRELIMINARY / EXPLORATORY.** The primary phase traces are the P1 living trajectories with moving aligned CliffordCLR bonds. Noise is added after the measurement, with no new motion or power input. The controls use the same error pairs. The ideal control projects onto the additive solutions of the visible facts and receives the same measurement noise. Its clean version is the direct information reference. Each arm consumed the same bank of signed responses or equivalent matrix entries.

| Positive masked grid, 1,152 paired readings per arm | Exact tables | Living wins | Living losses |
|---|---:|---:|---:|
| Living | 537 | — | — |
| Fixed, equal time | 537 | 0 | 0 |
| Fixed, equal accumulated pull | 537 | 0 | 0 |
| Fixed, double strength | 538 | 0 | 1 |
| Noisy direct projector | 538 | 0 | 1 |

Every arm gave the same masked operating brackets. The required 5 percentage point advantage over each comparator failed. Uniform quiet bond growth can change elapsed pull, yet the instrument and acceptance checks already explain these outcomes. The comparison counts are paired across the grid. They are not independent replications.

**PRELIMINARY / EXPLORATORY · Last passing / first failing σ in µrad.** For the complete and masked panels, retained dimension stayed correct at every level. Sparse panels already had extra unconstrained directions at zero noise. Every sparse dimension, set and table reading failed. Missing information and sensor error are distinct failure modes for this decoder.

| Living stratum | Accepted counts | Generators |
|---|---:|---:|
| Complete, pooled | 50 / 60 | 80 / 90 |
| Masked, pooled | 50 / 60 | 90 / 100 |
| Masked, 2 dimensions, cap 3 | 50 / 60 | 80 / 90 |
| Masked, 3 dimensions, cap 2 | 40 / 50 | 80 / 90 |
| Masked, 4 dimensions, cap 1 | 80 / 90 | 160 / 180 |
| Sparse | Failed at 0 | Failed at 0 |

The shapes vary in more than dimension. Only the last masked shape excludes repeated powers. The complete and masked draws differ, so a difference between their brackets cannot isolate a causal benefit of deleting clues. Noise is independent Gaussian per sign, sensor and tap. The levels share draws and repeated panels share underlying tables. No hardware calibration, universal threshold, prime-name or distribution inference, or claim about the Riemann hypothesis follows.

### Custody

**PRELIMINARY / EXPLORATORY.** No new physical trajectories. We reused all 72 assessment archives with 3 new noise directions per panel at 16 positive levels, plus the clean case, across 5 instruments. The total is 17,640 matrix readings excluding the separate fixture. To avoid the [previous numerical issue](../POST_RUN_REVIEW.md), the cone test uses bounded-variable least squares throughout, recomputing residuals from returned coefficients. The P1 thresholds stayed fixed. All 6 development tests passed under ordinary and optimized Python.

The [ordinary run](../../../../results/geometry_of_number/primes/robustness/sweep-run.json) used 189.08 s and 114,163,712 bytes peak RSS. The [optimized replay](../../../../results/geometry_of_number/primes/robustness/sweep-replay.json) used 174.34 s and 114,360,320 bytes peak RSS, matching all 76 deterministic files byte for byte. Both Python modes reproduced the full report from the saved readings.

- Source lock `a2750eb525be779f0a152fea5842fb8e2a4dbc1e` · [Bundle record](../../../../results/geometry_of_number/primes/robustness/sweep/lock.json) · pre-run SHA-256 `5c3c303055d87a0a5f1ec9c613de90e2a6e4705b51d76534452bf507db0403f9`
- Raw commit `a4199bbb633ce8e0d09002766b25b0e854241db5` · [Deterministic manifest](../../../../results/geometry_of_number/primes/robustness/sweep/receipts.sha256) · SHA-256 `31c6f7ab9c75ff1e332557b832d4eb9863b7ccc2735164196d06e182a63b0381`
- [Report JSON](../../../../results/geometry_of_number/primes/robustness/sweep/report.json) · SHA-256 `bd539dcf271b19d89d09ce802c5ab9a86fa99f37959643a6ee53a545975e7bc4`
- [Results checksums](../../../../results/geometry_of_number/primes/robustness/SHA256SUMS) · SHA-256 `a84cb292b9af5caa82c51dba7c397c47353d9c9217c1f7920de1fdf575694598`
