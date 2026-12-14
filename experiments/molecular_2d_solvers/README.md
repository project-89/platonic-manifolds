# M2D-03 · Does better convergence improve 2D molecular retrieval?

**PRELIMINARY / EXPLORATORY** · Program 4B · 14 December 2026

## Story Emerging from the Data

We can settle the geometry much more precisely. Almost all the winning
classes stay the same. In the primary E7c comparison the median relative
force fell by a factor of about 1,430, yet changing the optimizer changed
only **5 of 3,033** class decisions at 128 labels. That makes unfinished
optimization a weak explanation for the recall gap on this graph.

The readout itself matters. A molecule's direct evidence sometimes helps
its competitors under profile scoring. Returning that evidence to its own
reference recovered some original neighbors. At 768 labels the combined
E7c score recovered most of the profile loss. At 128 labels it still
trailed direct voting. The full geometry comparison also found a benefit
from retaining radius in one higher-label setting. Direct similarity
remains the reference classifier.

[Interactive results](../../results/molecular_2d_solvers/comparison.html) ·
[Roadmap](../../docs/MOLECULAR_2D_ROADMAP.md) · [Replay](REPLAY.md) ·
[Underlying proofs](../molecular_2d_geometry/lean/survey/README.md)

## A · A direct match can help its competitor

[Protocol](PROFILE_PROTOCOL.md) · [Pre-run review](PROFILE_REVIEW_R1.md) ·
[Post-run review](PROFILE_REVIEW_POST.md) ·
[All measurements](../../results/molecular_2d_solvers/profile/summary.json) ·
[Receipts](../../results/molecular_2d_solvers/profile/receipts.sha256)

**PRELIMINARY / EXPLORATORY** · Class-balanced recall in percent.
All four readouts use the same 768 training structures per graph.
The combined score adds a direct term whose multiplier comes from
training rows. Permuted reassigns the same evidence to other references.

| Input | Labels | Direct | Profile | Combined | Permuted |
|---|---:|---:|---:|---:|---:|
| E7c | 128 | 12.56 | 10.57 | 10.91 | 9.99 |
| E7c | 768 | 24.73 | 19.93 | 24.68 | 19.40 |
| Atom pairs | 128 | 11.93 | 10.82 | 12.16 | 10.38 |
| Atom pairs | 768 | 21.46 | 18.16 | 20.73 | 16.57 |

**HONEST NULL on the three-part test.** At 128 labels E7c combined minus
profile was +0.33 points [−0.44, +1.10], combined minus direct −1.66
[−2.92, −0.50] and combined minus permuted +0.92 [+0.08, +1.85].
The combined readout kept 64.38% of the direct neighbors, up from 57.30%.
At 768 labels combined minus profile was +4.74 [+2.85, +6.87], with
combined minus direct −0.06 [−2.37, +2.55]. We did not test an interaction
between label counts.

**PROVEN (Lean 4)** · With zero self-affinity, a candidate's coordinate
contributes nothing to its own profile numerator. It can contribute to
a competitor's numerator. [Rank.lean](../molecular_2d_geometry/lean/survey/Rank.lean)
gives the exact reversal condition for fixed references.

**PRELIMINARY / EXPLORATORY** · On E7c at 128 labels, 12,950 of 30,330
direct neighbor positions fell out of the profile top ten. In separate
one-coordinate checks, removing just the missing neighbor's affinity from
the query restored that neighbor 2,703 times (20.87% of losses). Each mask
asks a different question. These returns cannot be counted as a single
repaired vote. The gain-one training recovery lower bound had median
0.335 for E7c and 0.471 for atom pairs on RMS-scaled profiles. This limits
linear score reconstruction under the stated gain cap, independently of
classification accuracy.

**Tie check.** Reversing the graph candidate order changed the selected
support on 0.74% of E7c and 5.55% of atom-pair rows pooled across references
and queries. At 128 labels this changed 0 and 30 sparse-profile predictions
respectively. Reversing only the final voter order changed 0 and 18 direct
predictions. The original graph convention remains fixed for B. A solver
advantage that depends on alternate graph tie resolutions remains possible.

## B · Convergence and retrieval separate

[Protocol](SOLVER_PROTOCOL.md) · [Pre-run review](SOLVER_REVIEW_R1.md) ·
[Post-run review](SOLVER_REVIEW_POST.md) ·
[All measurements](../../results/molecular_2d_solvers/solver/summary.json) ·
[Receipts](../../results/molecular_2d_solvers/solver/receipts.sha256)

**PRELIMINARY / EXPLORATORY** · Fits reaching a relative force of 10⁻⁶
within 400 accepted steps. Both iterative methods started from identical
unit rows. The smaller 100-step cap yielded zero converged fits in either
method. The four spectral controls use a closed-form extension with no
iteration test.

| Objective | E7c gradient | E7c L-BFGS | Atom pairs gradient | Atom pairs L-BFGS |
|---|---:|---:|---:|---:|
| Capital p = ½ | 0/15 | 12/15 | 0/15 | 15/15 |
| Capital p = 1 | 0/15 | 10/15 | 0/15 | 11/15 |
| Lohe γ = 10 | 0/15 | 15/15 | 0/15 | 15/15 |
| Lohe trace γ | 0/15 | 11/15 | 0/15 | 15/15 |

**Stationarity criterion passed. HONEST NULL for the primary retrieval
and joint-readout criteria.** For E7c, p = ½, 128 labels and a 400-step
cap, median force went from 1.35 × 10⁻³ to 9.44 × 10⁻⁷. Direction-only
recall changed from 11.15% to 11.13%, a paired change of −0.024 points
[−0.107, +0.030]. The L-BFGS shortfall versus direct was 1.44 points.
Joint minus angular was +0.10 [−0.37, +0.61], with joint minus direct
−1.34 [−2.75, +0.16]. All scores use the same single linear pull of
self-excluded references and held-out queries. The later query settling
and live update from M2D-02 are outside this comparison.

**Clock comparison.** In the first run, all 120 objective and graph pairs
had at least one completed step per method at their shared deadline
(15 of 15 for each input and objective). L-BFGS had the higher objective
in all 120 pairs at that deadline. On E7c, p = ½, the median force then
was 9.29 × 10⁻⁵ for L-BFGS and 1.35 × 10⁻³ for gradient ascent. The
median total solver times were 2.71 and 1.68 seconds respectively.
One L-BFGS evaluation including solver overhead cost a median 8.47 ms
versus 3.12 ms. In the optimized-Python replay all 120 matched pairs
again had a completed step on both sides and a higher L-BFGS objective.
These measurements depend on machine load and omit
common graph and vote costs. Better stationarity does not certify the
global optimum. The trace relaxation can remain unattainable under
rank and unit-row constraints.

### Leads for the next study

**PRELIMINARY / EXPLORATORY** · The following are secondary observations
from a panel of 424 paired comparisons, with unadjusted descriptive ranges.

- With 768 E7c labels the joint Capital p = ½ L-BFGS readout gained
  2.09 points [+0.95, +3.47] over angular alone, reaching 21.72%.
  Direct remained ahead by 3.02 points. Radius alone scored 4.01%.
- The atom-pair resolvent at 128 labels reached 13.33% against 11.93%
  direct, a gain of 1.40 points [+0.07, +2.80]. This was the sole
  positive range against direct among the unweighted angular and joint
  comparisons. Check it on independent structures with alternate graph
  tie handling before treating it as an advantage.
- At 768 E7c labels, regularized whitening scored 25.88% versus 24.73%
  direct, a gain of 1.15 points [−1.07, +3.61]. At 128 labels that
  same filter trailed direct. No filter or width was selected.

**HYPOTHESIS** · In M2D-04, cross the training-only spectral width rule
with the direct control, a converged iterative reference where available
and the spectral controls. Measure both neighborhood retention and recall.
Before testing a new family, freeze the choice on inner scaffold folds.
Keep graph tie sensitivity separate from label coverage and solver error.

## Scope and custody

These two static diagnostics reuse 1,011 structures, 469 intact groups
and 27 classes. Each of three training draws covers the same five test
folds. The 3,033 decisions per input and setting do not represent 3,033
independent molecules. Ranges resample 469 structure groups 4,000 times
using fixed predictions and class weights. They exclude refitting and
simultaneous inference. No new data, active CLR advantage, 3D conclusion
or new-family transfer claim follows.

A locked at `0fd13ed`, raw results `153f84b`. B locked at `c909193`,
raw results `e7575ac`. The [runtime replay](../../results/molecular_2d_solvers/solver/replay.sha256)
retains the second solver clock series separately. Both studies
reproduced their deterministic records and summaries byte for byte.
The original and replay measurements took 29.56 and 27.56 seconds for A,
147.40 and 145.36 seconds for B. Maximum reported process RSS was
349,913,088 bytes for A and 424,984,576 bytes for B.
