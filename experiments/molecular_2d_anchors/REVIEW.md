# I5A · Reviews and verification

## R1 design review

**Story Emerging from the Data**

**PRELIMINARY / EXPLORATORY · R1 design review.** The fixed charts ask how many known correspondences make existing coordinate systems useful. Rebuilding both charts asks how few reference molecules suffice altogether. A divergence between these curves would be informative. Neither curve independently establishes a universal geometry. No blocking defect in the proposed direct-map design.

- **Avoid carrying the full map into a reduced fit.** In I5, `zeronn_q` and `gaussian*_q` already use all 768 pairs. Recompute the first leg from `live_q` and selected reference rows. Reserve test-name vectors for scoring. For Qwen, compare against centered native states in full space as in I5. Verify the 768 endpoint against the archive.
- **Report what the fit identifies.** Fixed charts permit at most *n* supported directions. Recentered charts permit at most *n* − 1. Record numerical rank and retained query norm before normalization. A one-pair partial map yields at most two opposite directions. A one-pair centered fit is undefined. Handle zero projections as abstentions with equal credit.
- **Keep one third visible.** At two anchors the only derangement in a centered chart reverses the fitted direction. At three, only two derangements exist. A matched-minus-shuffled gap can therefore overstate the improvement over chance. Report both accuracies, absolute gain over one third and ties.
- **Separate uncertainties.** Report variation across nested anchor paths separately from paired stem-cluster resampling of path-averaged triple scores. The 24 paths reuse the same drugs. Keep the smaller ATC panel separate and label two-path decoder results descriptive.

## Independent post-run atlas check

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY.** ZeroNN matching faded from 37.96% at 768 pairs to 35.91% at 96 and 33.41% at three. Refitting both charts gave a similar curve. The eight random-token controls remained competitive throughout. This supports a gradual loss of correspondence, with no clear minimum anchor count or unique advantage for ZeroNN.

**Independent replay passed.** I checked all 241 fixed-chart fits and 217 centered refits against the original I5 inputs. Direct SVD reproduced the cosine scores within 2.12 × 10⁻¹² and 1.70 × 10⁻¹¹ respectively, with identical credits. Sampled controls agreed within 1.51 × 10⁻¹³. Both strata’s means and paired cluster intervals matched.

No blocking defect. The new 768-pair control is one shuffle at 34.91%. The original I5 control averaged four at 32.51%. Keep those estimates distinct. The 12-pair advantage over shuffle was +1.29 points [0.51, 2.07], falling to +0.62 [−0.30, 1.43] at six. These are descriptive intervals conditional on the sampled paths.

## GPU and CPU checks by the authors

**PRELIMINARY / EXPLORATORY.** The new 768-pair forward pass reproduced the original 903 query states and the token log probabilities of the live, shared, native, unpatched and named conditions exactly. The [main replay](report.py) checks both. Every matched and shuffled GPU intervention also agreed with the offline map to the same winning-state credits. The CPU calculation uses projected query coordinates and full target norms. The GPU harness reconstructs the six full vectors.

[Separate decoder scoring](independent.py) visits candidates one at a time from the raw token log probabilities. It reproduces every matched draw and counts transitions relative to the unpatched prompt. At 768 pairs, 57 corrections and 42 losses produce 15 additional correct choices. [Counts by arm](../../results/molecular_2d_anchors/switches.json). The seven unit tests include nested subsets, partial rank and explicit SVD comparisons, shared first places and the pairing of the first decoder path with its shuffle.
