# M2D-I5 · Fresh 2D molecules in a frozen language model

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · 7B state matching replicated.** Given only
the held-out structure, a projection fitted on 768 other drugs picked
the right Qwen hidden state in 44.65% of three-way trials. Chance was
33.33%. The signal was much weaker at the decoder. Just 15 more names
won than with the unpatched prompt across 822 trials. The state result
did not survive a spelling adjustment. A name-sensitive correspondence
is defensible here. A shared semantic isomorphism remains unestablished.

**PRELIMINARY / EXPLORATORY · 14B pending.** The 7B checkpoint ran on
a Colab L4. Six 14B tests remain unmeasured. We kept their six slots
in the 12-test Holm family when computing conservative upper bounds
for the six available tests. The 14B pilot used 63 development molecules.
Its 30 correct names are not evidence from the fresh panel.

[Inspect 7B controls](../../results/molecular_2d_replication_gpu/seven/comparison.html)
· [Inspect the first rotation](../../results/molecular_2d_replication_gpu/bridge/comparison.html)
· [Protocol](PROTOCOL.md) · [Independent checks](REVIEW.md)
· [Replay](REPLAY.md) · [SHA-256 receipts](../../results/molecular_2d_replication_gpu/receipts.sha256)

## 7B · Which state did the molecule predict?

**PRELIMINARY / EXPLORATORY** · On the primary set, 2D geometry
identified 367 of 822 named states. It gained 10.68 percentage points
over the mean of four shuffled fits, with a paired descriptive 95%
interval of +7.06 to +14.29 points. The advantage over fixed edges was
+2.19 points [+0.36, +4.01]. ECFP4 trailed by 3.77 points [−0.12, +7.79].
Neither baseline comparison cleared the full corrected family. The
smaller therapeutic-class check favored fingerprints by 11.11 points.

| Three-way state matching | Stem · 822 drugs | ATC · 81 drugs |
| --- | ---: | ---: |
| Live 2D | 44.65% | 49.38% |
| Shuffled fit, mean of four | 33.97% | 30.25% |
| Unrelated molecule | 32.24% | 25.93% |
| Fixed edges | 42.46% | 45.68% |
| ECFP4 | 40.88% | 60.49% |
| Spelling, given the name | 93.92% | 97.53% |
| Live 2D against the spelling residual | 30.41% | 18.52% |
| Shuffled fit against that residual | 34.03% | 37.04% |

The spelling predictor had the true name. It learned a map from
character fragments on the 768 reference names. Subtracting its predicted
state from each target removed the molecular advantage. This subtraction
can remove information shared by spelling and chemistry or overshoot
the true spelling contribution. It does not prove spelling explains the
entire signal. A claim about identity independent of spelling stays open.

In a separate descriptive check, 7B live patches chose 289 of 822 raw
names (35.16%). Relative to the anonymous prompt, 57 choices became
correct, 42 became wrong and 51 moved between two wrong answers. In
189 of the 274 triples all three patches still selected the same name.
The state advantage translates into much less change in what the model
would choose.

**PRELIMINARY / EXPLORATORY** · The conservative adjusted one-sided
p values for the primary state comparisons were 2.78 × 10⁻⁷ against
swapped donors, 1.81 × 10⁻⁵ against shuffled fits, 0.168 against fixed
edges and 0.421 against ECFP4. Both spelling-residual comparisons
adjusted to 1. The tests cluster by the exact stem field. The displayed
intervals resample whole triples 10,000 times and are descriptive.
The ATC rows carry no significance test. See the [raw GPU archive](../../results/molecular_2d_replication_gpu/qwen-7.zip),
[per-triple data](../../results/molecular_2d_replication_gpu/seven/triples.npz)
and [all 7B results](../../results/molecular_2d_replication_gpu/seven/report.json).

## What reaches the language atlas before any LLM?

**PRELIMINARY / EXPLORATORY** · The live molecular projection identified
312 of 822 stem-matched names in the ZeroNN chart. This was 5.44
percentage points above the mean of four shuffled training fits. The
paired descriptive 95% interval was +2.01 to +8.97 points. Replacing
the atlas with random vectors for the same tokens gave a similar signal.
The live-minus-Gaussian difference was −1.02 points [−4.15, +2.17].
A transferable association with name structure can arise from shared
token spelling. This experiment does not establish a privileged
semantic rotation.

| Three-name accuracy | Stem · 822 drugs | ATC · 81 drugs |
| --- | ---: | ---: |
| Live 2D → ZeroNN | 37.96% | 46.91% |
| Mean of four shuffled fits | 32.51% | 30.25% |
| Fixed edges → ZeroNN | 37.23% | 48.15% |
| ECFP4 → ZeroNN | 36.37% | 39.51% |
| Live 2D → Gaussian, eight dictionaries | 38.98% | 40.74% |

The smaller ATC check gives a live-minus-Gaussian difference of +6.17
points [−2.01, +14.35]. Each dictionary defines its own name targets.
We fitted the structure-to-name map on 768 reference pairs, then ranked
the held-out candidates by cosine in that dictionary's 256-dimensional
chart. This [separate diagnostic](bridge.py) stops before any language
model. It was added after locking the principal tests. It carries no
significance gate and cannot decide either Qwen prediction.
[Raw cosine tables](../../results/molecular_2d_replication_gpu/bridge/scores.npz)
and [intervals](../../results/molecular_2d_replication_gpu/bridge/report.json)
are retained for every fit and dictionary.

## What went into the models

**PRELIMINARY / EXPLORATORY** · A 2D molecular graph supplied the
query. It entered the 100,000-anchor, 512-dimensional molecular
manifold through 25 neighbors with eight living CLR edge updates.
The measured relative change in query edges was 0.261. The fixed-edge
control skipped those updates. ECFP4 used a conventional fingerprint.
All routes kept a 256-dimensional centered chart and 768 reference
molecule–name pairs. Direct routes used one orthogonal fit. The
ZeroNN route used two, passing through the 1,024-dimensional language
geometry of the [partial 9.2-billion-token atlas](../../atlases/partial_9b2_window5/README.md).
Eight Gaussian dictionaries used the same reference-name tokens and
pooling. No test name entered a molecular projection. Paired names
did enter the fit, so this design tests generalization from known
correspondences. It cannot establish unsupervised alignment.

We replaced the six subject positions of an anonymous prompt after
block 7 of 28 in Qwen2.5-7B or block 12 of 48 in Qwen2.5-14B. Each
frozen base checkpoint received identical input coordinates and used its
own training-only target chart. The state test ranked three native
name states by centered cosine. The raw answer test ranked three supplied
names by mean log probability per token. A separate gain score subtracted
the anonymous prompt's preference for each answer. Gain can improve
without changing a single winner. This experiment never asked the model
to freely generate a name.

## What changed since the pilot

**PRELIMINARY / EXPLORATORY** · We screened 16,784 [ChEMBL release 37](https://chembl.gitbook.io/chembl-interface-documentation/about)
records. The 903 selected drugs had no identity overlap with the 109,196
historical connectivity keys. No qualifying multi-ring scaffold or
ECFP4 similarity ≥0.40 crossed between the new drugs or to the earlier
named comparison set. Structural neighbors in the unlabeled bath were
allowed. Of the 903, 536 had an anchor with similarity ≥0.40 and 165
shared a qualifying scaffold with an anchor.

The [pilot](../molecular_2d_gpu/CUDA_RESULTS.md) included 62 of 63
drugs at ChEMBL maximum phase 4. Here 26 were phase 1, 741 phase 2 and
136 phase 3. We cannot measure prior exposure inside Qwen. Every triple
matched the number of Qwen tokens across all three roles. The 274 primary
sets shared an exact USAN stem field, sometimes a composite. Two labels
contributed 60 sets. The 27 supporting sets shared a three-character ATC
prefix. These are different matching rules. Neither recreates I4's
original near-versus-far spelling contrast.

**PROVEN (Lean 4)** · With equal donor roles and split ties, the mean of
the two cyclic wrong-donor accuracies is exactly (1 − correct accuracy)/2.
Above-chance matching and beating these swaps are one result. The
[proof](lean/README.md) explains why the separately shuffled reference
fits matter. It proves no model score.
