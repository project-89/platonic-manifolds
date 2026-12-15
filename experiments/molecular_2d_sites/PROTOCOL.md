# M2D-I2 · Where can a donor's identity enter the decoder?

**HYPOTHESIS** · Replacing the whole name at an earlier block will carry
more of the intact prompt's mechanism preference than replacing only the
final colon. An actual native state can be more informative than a patch
estimated from molecular geometry. Freeze this design before any I2 score.

**PRELIMINARY / EXPLORATORY** · Reuse the three frozen base recipients,
ChEMBL phrases and 1,011-row development cohort from [I1](../molecular_2d_intervention/README.md).
No claims about unique therapeutic mechanisms, free generation or a
one-to-one correspondence between the two manifolds. An intact name
exposes the answer to the secondary copying task.

## Three sealed stages

1. **Calibration** uses 59 I1 pairs. For each of the three positions select
   its depth with the highest pooled mechanism assignment score. Then select
   the highest scoring of those three finalists. Break exact ties by more
   correct minus reverse flips, then subject before colon before span,
   then early before middle before late. Save these choices before opening
   validation. No name task participates.
2. **Validation** uses the remaining 60 I1 pairs. The two sets are disjoint
   by structure group and mechanism phrase. Connected components of shared
   labels stay together, so the class mixture can shift. The original I1
   outcomes are already known. Evaluate all three locked finalists, with no
   switching. Proceed only if the single overall winner and intact prompt
   each have lower pair bounds above 50% and exceed half on at least two
   recipients, the winner has more correct than reverse flips, and the
   winner retains at least half the intact lift on point estimates. The
   margin is (winner − ½) − ½(intact − ½). Report its interval as well.
   Failure stops the run. No runner-up, subgroup or secondary task rescue.
3. **Transfer**, conditional on the mechanism gate, uses 27 previously
   unmatched pairs with 54 different structure groups outside the original
   I1 pairs. Labels can repeat across these stages. Use one label-blind
   sample of 768 training references excluding every transfer group, with
   no transfer calibration. Prior I1 map training may have used these
   molecules. This is a new pairing within an existing cohort. Use the
   validated site and depth only, with the same slot placement and tests.
   Repeat the native gate on these pairs. For direct evidence require it,
   a live score with lower bound above half and at least two recipients
   above half, and positive paired lower bounds against both shuffled
   training and unrelated donors. Incremental advantage additionally
   requires positive lower bounds over fixed edges and fingerprint.
   The two bridge scores and name task are descriptive only.

[Panel](../../results/molecular_2d_sites/panel/panel.json) prepared at
`12ebd70`. In each pair both donors have the same broad class and different
single unmasked archived mechanism phrases. For new pairs retain I1's
one-token maximum name length difference in every recipient and maximize
matching cardinality then minimize length mismatch. The old fold restriction
is replaced by the common disjoint training split. Both members must fit
the six slots. Use the frozen [model bytes](../molecular_2d_intervention/models.json).

## Equal positions and causal comparisons

Construct the prompt at token level. Keep the tokenized `Drug:` prefix
and suffix from `Drug: unknown\nMechanism of action:` (secondary suffix
`\nDrug name:`). Right-align the subject, including its leading space,
inside six positions. Fill unused positions on the left with single space
tokens, including for the neutral host whose last subject token is
` unknown`. Actual and anonymous prompts always have equal positions.
The input IDs are archived. Do not interpret this matched colon as a
literal rerun of I1's shorter, unpadded host.

Extract named states from the prefix ending at the final colon, with no
answer tokens. Replace residuals in the neutral host after ¼, ½ and ¾ of
the blocks (round half up). These are blocks 8/16/24 for SmolLM2,
7/14/21 for Qwen2.5 and 7/13/20 for Gemma 2. The subject patch replaces
the last name token, the colon patch the final prompt token, and the span
patch the entire six-slot field including any coincident space states.
Resume all remaining layers without modifying other positions. The lower
layers of the neutral sequence retain the original anonymous context.
Fixed weights measure the intervention. The intact prompt is a separate
text control. Check shared pair-mean state and unpatched host for exact
ties, with shared class centroid also required to tie during transfer.

**PRELIMINARY / EXPLORATORY** · Transfer uses the existing 512D, 100,000-anchor
bath and eight live query CLR steps, with fixed query edges and ECFP4 as
baselines. The entire selected tensor is flattened before one centered
rank-256 PCA and one orthogonal fit, never six independent 256D maps.
All fitted quantities and the common centered radius come from reference
rows alone. Train on the corresponding named residuals. The direct and
two-leg molecular routes receive only a test structure. The two-leg
routes use the 1,024D ZeroNN atlas or a Gaussian dictionary to encode
training names. Derange training targets and substitute unrelated held-out
donors as in [maps.py](maps.py), one seeded draw per control shared across
tasks and recipients. Privileged comparisons use the name's atlas vector,
the native state, and that same state after target PCA truncation plus
common-radius reconstruction (oracle). This last diagnostic bypasses
molecular prediction and isolates losses in the target representation.

## Measurement

**PRELIMINARY / EXPLORATORY** · Inherit the I1 mean teacher-forced token
log probability, without EOS. In each 2×2 table compute
D = (AA − AB) − (BA − BB). Count 1 above 1e−6, 0 below −1e−6 and half
in between. Count correct and reverse changes of winner separately using
the same tolerance on each margin. Average the three recipients within
pair then average pairs equally. Resample pair indices 10,000 times with
all arms together using seed 891384. Use descriptive 95% percentile
intervals conditional on the fits and fixed recipients. Report class
means for sensitivity. Reused phrases and small panels limit inference.
No population significance tests. Interpret the two tasks separately.
Mechanism pairing alone controls all stage transitions.

**PROVEN (Lean 4)** · [Patch and margin identities](lean/README.md) concern
exact operations. They do not guarantee the behavior of the decoder,
the numerical implementation or the strength of any empirical effect.
