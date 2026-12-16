# What a quiet lattice can still tell us

## Story Emerging from the Data

Imagine giving the same series of pushes to a system and its mirror image. Set every moving part back to the same position. A gentle touch anywhere gives the same ordinary reading in both. Is anything left of the difference?

In our rotation experiment, yes. Touch two sites together in perpendicular directions and their shared partner moves one way in the original and the opposite way in the mirror. During the earlier pushes, the connections had changed differently around a triangle. The later joint touch picked up which way that imbalance ran. Averaging each connection with its reverse silenced the effect. Moving the earlier pushes farther apart made the signal faint.

We also found a limit. Some arithmetic tables gave the same delayed response even when we changed the answer. We could predict when the reader would return the product, answer the inverse question or tie. And when we asked about several memories at once, the earliest thing we wrote sometimes displaced a correct answer. Even a simple sum of the individual traces reproduced those mistakes.

The distinction we can defend is precise. Under the supplied rules, what a system can tell us depends on how we disturb it. The next test is whether the directional signal remains readable with noise and competing histories.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · Three independently run panels.** [Interactive results](../../../results/geometry_of_number/response/comparison.html) · [Pre-run review](REVIEW.md) · [Independent rescoring](POST_RUN_REVIEW.md) · [Replay and raw data guide](REPLAY.md). All products were supplied. The cases are related deterministic tests. There is no fitted reader, population inference, arithmetic discovery, general dimension advantage, or inference about the Riemann hypothesis.

### R-U3 · Predicting inverse answers

**PRELIMINARY / EXPLORATORY · Forecast PASS, exact product retrieval failed.** After a living write, every actual choice, including the identity of the wrong answer and every abstention, matched the [locked table-only forecast](PROTOCOL.md). This held after a phase reset and in the naturally settled condition. Both reads used the same histories. The observer saw only the cue and response. An informed grader predicted the choices separately. [Report](../../../results/geometry_of_number/response/inversion/report.json).

| Table · PRELIMINARY / EXPLORATORY | Questions | Product | Inverse only | Abstention | Forecast misses |
|---|---:|---:|---:|---:|---:|
| Twin A | 210 | 114 | 0 | 96 | 0 |
| Twin B | 210 | 114 | 0 | 96 | 0 |
| Circle | 420 | 42 | 0 | 378 | 0 |
| Mixed | 930 | 642 | 96 | 192 | 0 |
| Total | 1,770 | 912 | 96 | 762 | 0 |

**PROVEN (Lean 4) · Conditional response.** [Inversion.lean](lean/README.md) gives the exact zero-phase derivative. Given the specified role weights, a⋆b and the missing input x in a⋆x=b receive the same input benefit. The term for rows producing a can penalize one of them. A reader minimizing response selects the other. When the relevant terms agree, exchanging the two choices leaves the measured entry unchanged. Special sites and the actual strengths reached by the flow need separate checks.

**PRELIMINARY / EXPLORATORY · Controls.** Within each weight class the measured spread was zero. Removing just the ordinary output-a contrast produced the predicted 384 ties and 546 products on Mixed. The other tables already tied whenever the choices differed. Frozen, double, mean and residual-only controls always tied. Shuffled strengths recovered 68/1,770 products. For the twins, exchanging high parts 2 and 3 relabels one table into the other. We held site labels fixed and reversed the relevant translation. All 32 designated products changed, while the largest change anywhere in the four writers' measured slope matrices was 2.14 × 10⁻¹⁴ or less. The exact theorem has narrower premises than that numerical check. Given both inputs at once, the unit-weight interaction recovered 885/885 unordered products. That positive control has more information.

### R-U4 · What interfered?

**PRELIMINARY / EXPLORATORY · Mixed.** The [sequence study](../capacity/PROTOCOL.md) used four fixed histories in the same 16-site XOR table. For each query the reader knew the number of writes and one new cue. It ranked the response at all other sites. [Report](../../../results/geometry_of_number/response/capacity/report.json).

| Writes · PRELIMINARY / EXPLORATORY | Complete set | Complete in order | No answer was a written site |
|---|---:|---:|---:|
| 1 | 56/56 | 56/56 | 56/56 |
| 2 | 52/52 | 52/52 | 48/48 |
| 3 | 48/48 | 42/48 | 39/39 |
| 4 | 18/44 | 3/44 | 0/23 |
| 5 | 19/40 | 1/40 | 0/17 |
| 6 | 20/36 | 0/36 | 0/14 |
| 7 | 21/32 | 0/32 | 0/11 |
| 8 | 22/28 | 0/28 | No such queries |

**PRELIMINARY / EXPLORATORY.** All age-matched solitary writes succeeded. The mean and fixed controls tied. At load 8 the odd-parity class maps to itself, and each ordering gave 7/7. For the block of consecutive symbols, forward gave 1/7 and reverse 7/7. The eligible questions change at each load. The late increase in aggregate accuracy cannot establish a recovery in capacity. Among repeated writes, only load 2 passed exact chronology and oldest-first priority. Newest-first never passed.

**PRELIMINARY / EXPLORATORY · Post hoc.** All 80 set misses admitted the first written site itself, dropping one answer from slot 4, 5 or 6 (27, 51 and 2 cases). Adding the age-matched isolated responses above silence produced the very same set and first choice for every one of the 336 queries. The slopes themselves differed. This calculation uses extra histories. It shows that simple superposition can explain the decisions on these cases. It leaves open what another reader could recover. [Row-level diagnostic](../../../results/geometry_of_number/response/memory_errors.json) · [Source](inspect_results.py).

### R-U5 · The sign of a remembered turn

**PRELIMINARY / EXPLORATORY · PASS on one motif.** The [orientation study](../dimensions/PROTOCOL.md) changed a clock on a circle to a unit quaternion, keeping one adjustable scalar strength per ordered product. After three orthogonal pushes, we reset all rotors to identity. The reader knew the first two sites in order and had a supplied orientation frame. XOR wiring already identifies the third site. The sign of the final push was the unknown. [Report](../../../results/geometry_of_number/response/dimensions/report.json).

| Gap g between writes in units of 1/8 · PRELIMINARY / EXPLORATORY | Sign and site | Shuffled | Minimum normalized margin |
|---|---:|---:|---:|
| 0.125 · primary | 12/12 | 6/12 | 0.014512 |
| 0.5 | 12/12 | 6/12 | 0.00097657 |
| 2 | 12/12 | 6/12 | 0.0000001418 |

**PRELIMINARY / EXPLORATORY.** The last margin barely clears 10⁻⁷. These are gaps during writing. The delay after the final push is fixed. Halving integration steps preserved every decision. A cyclic rotation of the write axes preserved the result. Mirrored works matched within 7.11 × 10⁻¹⁵ across arms, and live reversed strengths transposed exactly. Swapping the two strength records swapped the sign every time. Frozen unit and double, mean, pair averaging, omitting the write cross product, and resetting positions before the final push all yielded ties. The six permutations are symmetry checks on a single triangle. There is no claim of robustness to noise, unique need for quaternions, physical chirality, holonomy or a speed advantage over a direct register.

**PROVEN (Lean 4) · Snapshot.** [Orientation.lean](../orientation_proof/README.md) proves invariance of the linear incidence matrix under row reversal. On a closed commutative triangle the transverse component after perpendicular probes is sin²(h) times the difference of the total clockwise and counterclockwise weights. Reversing the weights flips this quantity. Averaging opposite weights cancels it. The directional information is already present in the final strengths. The quaternion flow, the creation of this record and its usefulness in other systems are outside the proof.

### Provenance

- Source and inversion proof `bb78b83c2ef3f8923404fe8c2a4679c596f66ef5`
- Raw receipts `bda172c2781f6599c6aec0b98cac29c0d5e0c711`
- Separate orientation proof `3a18b4eb658b8d659ce0bad830bc16c8d912b42a`
- Source bundle SHA-256 `ca90112a414f529eff61c0fe43ee510837bb5b125290b2aae6ce433eed13bca5`
- [Raw manifest](../../../results/geometry_of_number/response/SHA256SUMS) SHA-256 `74606def69877f5eab94bb30e9af6d53ee17eb80d38d729b696bbe5f3c9d7f1d`
- All 11 tests passed both ways. Original and optimized replays agreed byte for byte on all 12 scientific files. The later chart and error inspection are separate from the original assessments.
