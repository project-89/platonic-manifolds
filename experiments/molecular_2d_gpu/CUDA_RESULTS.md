# Qwen2.5 and 2D molecular identity · 0.5B through 14B

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · HOLD** · The clearest signal appeared
before the model chose a word. At 7B, the molecular projection picked the
correct hidden state for 34 of 63 drugs. An unrelated donor got 20 and
the shuffled fit got 15. The 14B checkpoint also separated from these
controls on hidden states. Conventional ECFP4 fingerprints got one more
state right at each size. The size comparison leaves the contribution
of live adaptation unresolved.

**PRELIMINARY / EXPLORATORY** · At 14B the route through ZeroNN ranked
30 names first, compared with 22 for either unrelated donors or shuffled
training targets. A matched Gaussian code bridge reached 27. The three
extra correct names are a lead for replication. The paired interval
includes both a disadvantage and an advantage for ZeroNN. Larger models
did not consistently improve the advantage conferred by the correct molecule.

[Inspect sizes and controls](../../results/molecular_2d_gpu/cuda/sizes.html) ·
[Protocol](PROTOCOL.md) · [Full numerical report](../../results/molecular_2d_gpu/cuda/report.json) ·
[Independent checks](REVIEW.md) · [Reproduction](CUDA_REPLAY.md) ·
[SHA-256 manifest](../../results/molecular_2d_gpu/cuda/receipts.sha256)

## Same inputs at every size

**PRELIMINARY / EXPLORATORY** · We tested five Qwen2.5 base checkpoints
on one 40 GB A100. Every model saw the same 21 three-drug sets, with each
of the 63 drugs serving once as donor. The donor patch replaced six early
positions in a prompt that otherwise identified the drug as unknown. The
model ranked the three supplied names using mean log probability per token.
The model never had to produce a drug name freely. The hidden-state test
matched the molecular patch to the nearest of three actual name states by
cosine after centering on the 768 references.

The 2D inputs came from the same 100,000-anchor 512D manifold and eight
living CLR query updates. The chart stayed at 256 dimensions and the
intervention stayed near one quarter of the way through each network.
The target chart and final orthogonal maps were fitted separately on the
same 768 references. The two-leg ZeroNN route passed through the 1,024D
language atlas on those references. No held-out drug name was used to
construct a molecular patch. The name and spelling controls do receive it.

## Where the correct donor helped

**PRELIMINARY / EXPLORATORY** · Counts out of 63. The uniform reference
is 21. All rows use the same 21 sets.
The shuffled fit breaks the final training correspondence. The unrelated
donor comes from a different triple. Fixed edges omit the live query updates.

| Base model | Live state | Unrelated | Shuffled | Fixed edges | ECFP4 | Via ZeroNN | Via Gaussian code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 27 | 23 | 20 | 28 | 24 | 30 | 26 |
| 1.5B | 24 | 20 | 22 | 23 | 27 | 25 | 23 |
| 3B | 24 | 17 | 23 | 26 | 26 | 25 | 26 |
| 7B | 34 | 20 | 15 | 32 | 35 | 32 | 34 |
| 14B | 30 | 19 | 17 | 28 | 31 | 26 | 31 |

At 7B, live state identification exceeded the unrelated donor by 22.22
percentage points [7.94, 38.10] and the shuffled fit by 30.16 [14.29,
46.03]. At 14B those differences were 17.46 [4.76, 30.16] and 20.63
[7.94, 33.33]. Live exceeded fixed edges by only two correct decisions at
each size. Neither comparison with ECFP4 resolved an advantage for live.

**PRELIMINARY / EXPLORATORY** · Correct raw name choices out of 63.
The final two columns are the ZeroNN route's own negative controls.

| Base model | Direct live | Fixed edges | ECFP4 | Via Gaussian code | Via ZeroNN | ZeroNN unrelated | ZeroNN shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 23 | 23 | 22 | 24 | 21 | 21 | 19 |
| 1.5B | 24 | 24 | 25 | 26 | 23 | 24 | 22 |
| 3B | 20 | 21 | 24 | 20 | 20 | 21 | 21 |
| 7B | 23 | 23 | 21 | 25 | 24 | 24 | 19 |
| 14B | 25 | 25 | 24 | 27 | 30 | 22 | 22 |

At 14B the ZeroNN route's margins in percentage points were +12.70
[1.59, 25.40] over its unrelated donor, +12.70 [1.59, 23.81] over its
shuffled fit and +4.76 [−3.17, 12.70] over the Gaussian bridge. At 7B
ZeroNN and its unrelated donor tied on name choice. The actual test name
through ZeroNN gave 37/63 at 14B, the spelling-only control gave 54/63
and the actual native patch gave 63/63. Those controls measure access to
identity when spelling is available.

## What changed between 0.5B and 14B?

**PRELIMINARY / EXPLORATORY** · Differences in percentage points, with
descriptive 95% percentile intervals from 10,000 paired resamples of whole
triples. The last column subtracts each size's score with an unrelated
donor before comparing the two sizes.

| Direct live endpoint | 14B minus 0.5B | Change in advantage over unrelated donors |
| --- | ---: | ---: |
| Nearest name state | +4.76 [−6.35, 15.87] | +11.11 [−6.35, 28.57] |
| Highest raw name score | +3.17 [−3.17, 9.52] | +1.59 [−6.35, 9.52] |
| Largest gain over the unpatched host | +14.29 [1.59, 26.98] | −4.76 [−23.81, 12.70] |

Every control-adjusted interval includes zero. In the last row the
correct-donor count rose from 20 to 29 but the unrelated count rose from
15 to 27. A larger gain over the unpatched prompt alone can overstate the
role of the correct molecular input.

**PRELIMINARY / EXPLORATORY · Post hoc** · [Winner changes](../../results/molecular_2d_gpu/cuda/winners.json)
measure switches from the unpatched host's top choice. At 14B the direct
patch changed 19 winners, correcting nine, losing five and changing one
wrong answer to another five times. The ZeroNN route changed 18, with
11 corrections, two losses and five other wrong answers. For 11 of
21 sets the 14B ZeroNN route chose the same name under all three donors.
It got all three right in only one set. Name preference changes do not
by themselves demonstrate that a model recovered the molecule's identity.

## Evidence limits and next test

**PRELIMINARY / EXPLORATORY** · These are the development triples from
[I4](../molecular_2d_triples/README.md). The report compares multiple
endpoints and sizes without a confirmatory threshold. The intervals are
unadjusted. Each negative control uses one locked permutation or dictionary.
Training data and architecture may change with size. These results do not
establish a scaling law, a ZeroNN-specific effect, a molecular-language
isomorphism or transfer of pharmacological mechanism.

**HYPOTHESIS** · Test the 7B and 14B checkpoints on a fresh, locked
inventory. Require the 14B ZeroNN route to beat multiple matched random
dictionaries, shuffled fits and unrelated same-class donors on raw name
choice. Keep state identification separate and require gains over
fingerprints and fixed edges before attributing a benefit to CLR.

## Execution record

**PRELIMINARY / EXPLORATORY** · All five downloads verified against their
cumulative reports. Times include checkpoint loading. Memory is peak
allocated PyTorch GPU memory. Each link opens the original checkpoint ZIP.

| Qwen2.5 | Block | Seconds | GPU GiB |
| --- | ---: | ---: | ---: |
| [0.5B](../../results/molecular_2d_gpu/cuda/qwen-0.5.zip) | 6 | 23.8 | 1.13 |
| [1.5B](../../results/molecular_2d_gpu/cuda/qwen-1.5.zip) | 7 | 45.2 | 3.08 |
| [3B](../../results/molecular_2d_gpu/cuda/qwen-3.zip) | 9 | 55.4 | 5.96 |
| [7B](../../results/molecular_2d_gpu/cuda/qwen-7.zip) | 7 | 110.9 | 14.40 |
| [14B](../../results/molecular_2d_gpu/cuda/qwen-14.zip) | 12 | 203.3 | 27.73 |

The [1.5B CUDA comparison with MLX](../../results/molecular_2d_gpu/cuda/parity.json)
gave agreement on 63/63 live state winners, 62/63 raw name winners and
58/63 gain winners. We used only CUDA scores in model-size comparisons.
The session terminated after the 14B download. Colab reported zero active
assignments and zero usage rate. No 32B checkpoint was requested.
