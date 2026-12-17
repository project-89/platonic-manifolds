# R-X7 · Can the reader learn which absences matter?

**HYPOTHESIS.** A reader may work out which steps a guide prefers by
comparing steps taken with those available. Then a destination repeatedly
passed over despite many attractive opportunities becomes worth checking.
Ask separately whether changing bonds adds anything beyond keeping counts.

## Hidden worlds and costs

Continue R-X6. Use 360 independent histories per source (24 cycles of the
15 lexicographic choices of four columns out of six). For episode i in
source s = 0,1,2 draw with default_rng([109101+i,s]). Choose an unbiased
parity offset, delete one uniform row among the 32 admitted by that parity
and draw 17 distinct positives. First draw uniform. Subsequent weights at
Hamming distance d are 4^(1−d) for near, 4^(d−6) for far or 1 for uniform.
Mix rows with seed 109099. Score each episode separately. No fitting on
other histories. No evaluation histories before commit. Test fixtures
use a disjoint seed range.

Spend the 17 positives (102 bits) once. All subsequent processing is
retrospective replay. Use the R-X5 signed chain to recover a unique
parity from all 63 nonempty masks. Require frozen, refined and direct
parity agreement. No sample keys, deletion, source label, sampler weights,
kernel menu, model odds or oracle replies enter the living reader.
It gets ordered six-bit positives, the parity language, Hamming geometry
and a hand-designed estimation and search procedure. It is told to look
for a dependence on distance. There is no claim of discovering the metric.

Order all 15 unseen candidates before answers. A separate exact membership
question costs one complete proposal and reply. Stop on first rejection
or certify full permission only after 15 yeses. Otherwise abstain.
Replay each possible deletion and the full rule at each history, recording
paid answers and stops. Positive histories alone certify neither absence
nor location of a hole. Full worlds are matched possibilities at the same
histories. Quantitative search costs condition on a deletion. No free new
observations, exhaustion signals, or queries to groups of rows.

## Learning a preference

For each of the 16 transitions and distance bin d=1..6, form indicators
A_t(d) for the realized step and shares B_t(d) among all remaining rows
under the full inferred rule immediately before that step. Send each
channel to its own R-X6 symmetric two-bond memory. Include an empty
channel and a constant 1/16 channel representing a single spread-out
event. Keep the same duration, drive, common read pulse, external-work
accounting and free capital as R-X6. For an input z let D(z) be the
empty pulse response minus the response after z. Estimate relative
preference in bin d by

    H(d) = [D(A(d)) + D(1/16)] / [D(B(d)) + D(1/16)].

The pseudocount and normalization are supplied. If all bonds are frozen,
use the neutral profile. No clipping, optimization or post hoc threshold.
Replay the original path through a fresh second bank, one channel per
candidate. Drive with each candidate's H share among all remaining rows
before each step. Ask in ascending final pulse order. No feedback until
the first paid answer. Physical trials use η=1, RK4 with 8 steps per 1/4
interval. Refine both banks to 16 steps. Require positive K, fixed-clamp
gain ≥ −1e−9 and state errors below 1e−6. Physical search phases round to
1e−9 for ties, all ties use independent default_rng([1091,i]) permutations
at mixed position i.

As a separate direction diagnostic apply the learned H to the 31 possible
initial destinations. Classify its predicted mean distance relative to
uniform as near below −0.5 bit, far above +0.5 bit and neutral otherwise.
This diagnostic never selects the search order. Require balanced accuracy
≥ 0.75 and recall ≥ 0.60 for each source to claim direction recognition.
Report confusion matrices. A neutral label is a prediction, never a proof.

## Controls and reference orders

* Freeze both banks. Also read live preferences with direct accumulation
  in place of the second bank, and drive that bank with the count profile.
  The matched simple count uses (1+ΣA)/(1+ΣB) and sums the resulting
  candidate shares. Include raw transition frequencies (1+ΣA), and the
  same corrected counts with the exact log correction. Compare like inputs.
* Shuffle the 17 examples independently via default_rng([1092,i]). Rebuild
  both banks with the shuffled trajectory. Also transfer only the shuffled
  first-bank profile to an intact second replay to isolate preference loss
  from changed opportunities. Shuffling preserves the set and may retain
  information. Scramble ownership of the final pulse via [1093,i] and
  invert to check restoration. Permuting independent identical probes is
  equivalent to permuting the written bond pairs before reading.
* Force near or far using the corresponding true kernel throughout and
  order by its exact deletion likelihood. For the exact hidden-source
  benchmark supply the complete menu and equal episode priors. For each
  source s and compatible deletion h calculate L(s,h) from the ordered
  draws. Sum over h to classify s. Sum over s and sort descending to
  minimize expected search cost conditional on this path. Keep the full
  path likelihood including normalization across sources. Separately report
  the privileged true-source optimum. Only this scorer may see true s.

## Scoring and stop rules

**PRELIMINARY / EXPLORATORY.** Lock per-history expected questions with
each alternative deletion weighted by P(h | ordered observations, true s,
one deletion). Report the three source means and their equally weighted
mean. Separately report cost under P(h | ordered observations, one deletion)
integrating over s, where the exact hidden model is optimal. The finite
true-source averages need not obey the latter ordering. Report actual paid
costs and cumulative discovery at each budget too. No pooling the matched
alternatives as independent data. Require correct resolution throughout,
uniform conditional cost 8 for all orders and no change in verdict with
time refinement.

* Search passes only if both live resolutions beat **each** exact fixed
  preference, frozen, scrambled and fully shuffled on balanced true-source
  expected cost, average below 8 on near and far separately, and beat
  both fixed preferences on realized balanced cost.
* To attribute a benefit to learning from order, require lower balanced
  conditional cost than transferring the shuffled preference to intact
  opportunities and higher balanced direction accuracy than shuffled.
* Added value from bond adaptation requires the above, direction recognition,
  and ≥ 0.05 fewer conditional questions than both the matched simple count
  and its log correction, with no loss against the simple count on either
  directional arm. Otherwise withhold any claim of advantage over counts.

These are descriptive finite gates. No population significance tests.
Retain negatives, raw arrays and manifests. Require byte replay from a
second clean archive. No extrapolation to natural primes or agency.

### Secondary mathematical check

For each observed path calculate what knowing the source is worth under
the hidden model itself. Subtract the posterior-weighted mean of the
three source-specific optimal costs from the optimal marginal cost,
using the same history throughout. Use source posterior weights given the
observed path and a deletion. Record this gap separately from empirical
source-conditioned averages. It is a value of information conditional
on the supplied model, with no new success threshold.

## R-X7b · Weaker preference, prospective extension after opening R-X7

The strong preference almost fully identified the source. Keep the primary
run and its failure to beat counts. Test overlap once on a disjoint panel.
Use --weak on both creation and rescore. Use 240 histories per source
(16 cycles), start at 110101 instead of 109101, and replace base 4 with
1.5 in both directional generators and the informed comparators. This gives
a 7.59375-fold weight contrast between distances 1 and 6 instead of 1024.
The unknown preference is still hidden from both banks, the count reader
and all other blind controls. The exact benchmark sees the new menu.
Preserve the original algorithm, fixed decision thresholds, tie and
permutation schedules by mixed index and every gate above. No tuning
or pooling across runs. Report failures and per-source behavior in full.
The source bundle for this extension is locked separately.
