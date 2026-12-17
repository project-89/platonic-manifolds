# Can two turns survive together?

## Story Emerging from the Data

We gave a lattice a sequence of pushes that ended with a turn. After putting every moving part back where it started, we wrote another turn and reset the moving parts again. We could still recover both directions. Sharing a site made little difference. Reversing just the connections around the earlier turn flipped only that answer.

The surprise came when we reused exactly the same cue for opposite directions. The earlier turn won. The later one was weaker even in a copy where the earlier slot had been silent. The lattice had been changing during the quiet time.

What happened to the weaker turn? We looked again after the main test. The direction of the reply revealed the earlier turn. Its strength also told us whether the later turn reinforced or opposed it. This required knowing where to listen, when the turns were written and how strongly each would speak on its own. A fresh test should check whether that reading works without such precise calibration.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U6.** [Protocol](PROTOCOL.md) · [Comparison](../../../results/geometry_of_number/directional/comparison.html) · [Raw summary](../../../results/geometry_of_number/directional/run/report.json) · [Pre-run review](REVIEW.md) · [Independent rescoring](POST_RUN_REVIEW.md) · [Replay](REPLAY.md). All cases use the same supplied XOR table on 16 sites, an oriented frame and ordered connections. Each sign is the final direction of a three-pulse event. No training, hidden test selection or population inference. The cases are related by symmetries.

### Locked question

**PRELIMINARY / EXPLORATORY · PASS for disjoint and shared sites.** The blind reader had to find the site and sign from a perpendicular probe at each cue. The correct site is determined by the supplied table. The substantive observation is the signed reply. Each distinct pair succeeded across all four sign combinations, both orders, both waits and both numerical step sizes at the specified per-output error budget of .001. The three shared cases put the common site in the same role, respectively first, middle or last. We made no test of arbitrary cross-role orderings.

| PRELIMINARY / EXPLORATORY · time between slots after reset | Pair | Both clean | Both guaranteed at .001 | Worst joint error limit |
|---|---|---:|---:|---:|
| 0 | Disjoint | 8/8 | 8/8 | .00215495 |
| 0 | One site shared | 24/24 | 24/24 | .00215426 |
| 2 | Disjoint | 8/8 | 8/8 | .00116307 |
| 2 | One site shared | 24/24 | 24/24 | .00116305 |

**PROVEN (Lean 4) · Conditional bound.** Under the [reset assumptions](../directional_proof/README.md) off-target transverse signals vanish exactly. Noise can lower the correct reading while raising another. With coordinate errors bounded by e and floor f, the signed target must exceed f + 2e. Supplying the target lowers this to f + e. The table gives rounded limits from numerical readings, with strict inequality required at the exact endpoint. Lean covers the ideal measurement rule. It does not certify the simulation or the writing process.

**PRELIMINARY / EXPLORATORY · Limits.** With no extra wait, every distinct pair still cleared .002. At .003 none retained the worst-case joint guarantee, yet 730/1,024 sampled joint readings succeeded. All still had the sign guarantee when supplied the site. After the longer wait, even .002 lost the blind joint guarantee, with 630/1,024 sampled successes. The noise bank reuses 32 vectors per cue across conditions. These totals count measurements. No distinct pair lost a joint guarantee at a grid point where both matched solitary controls retained it.

### What changed in the connections?

**PRELIMINARY / EXPLORATORY.** Frozen unit and double strengths, quiet controls, mean strength and averaging each pair with its reverse yielded clean ties throughout. Swapping the six ordered strengths around the older triangle with their reverses flipped its sign and preserved the second on all distinct pairs. Global transposition and mirror transfer flipped both. These identities are expected from the [orientation rule](../orientation_proof/README.md) at fixed final strengths. Every one of the 144 clean choices across both waits, including mistakes, agreed with adding the age-matched solitary responses above silence. The largest normalized amplitude discrepancy was 2.65 × 10⁻⁵ or less. The controls use extra histories. A direct last-sign register also solves all distinct pairs.

**PRELIMINARY / EXPLORATORY · Same cue.** Both repeated equal-sign histories succeeded at both waits. For opposite signs the identical cue cannot elicit two different decisions from this reader. It recovered the earlier sign on both clean histories at each wait. A last-sign register recovers the later sign instead. In isolation the earlier and later normalized magnitudes were .005974 and .004303 for the short schedule, .005642 and .002323 for the long one. On the later-only control, silent adaptation increased every initial unit strength to 1.209 or 1.647 by the start of the second slot. This is a possible cause of the weaker later write. We have not isolated the causal role of strength, elapsed time or effective spacing.

### Post hoc · What the size of a reply adds

**PRELIMINARY / EXPLORATORY · Additional information.** The [diagnostic](collision.py) supplies the site, the repeated cue, exactly two events and their schedule. It uses noiseless positive and negative solitary readings for each slot, sums them above silence and selects the nearest of those four predicted values to one measured response. No paired amplitude enters the calibration. We chose this analysis after observing the collisions. It changes the task and leaves the original failure intact.

| PRELIMINARY / EXPLORATORY · extra wait | Observed ++ | Observed +− | Observed −+ | Observed −− | Ordered histories recovered |
|---|---:|---:|---:|---:|---:|
| 0 | .010279 | .001645 | −.001645 | −.010279 | 4/4 |
| 2 | .007969 | .003305 | −.003305 | −.007969 | 4/4 |

**PRELIMINARY / EXPLORATORY.** [Saved values](../../../results/geometry_of_number/directional/collision.json). With calibration fixed, every reading is more than .001 from the nearest competing decision boundary. The data are two sets of mirror pairs on one motif at two spacings. A simple amplitude code constructed from solitary responses explains the separation. No evidence here of general sequence capacity, a unique advantage over explicit storage or the recovery of unknown timing.

### Reproducibility

**PRELIMINARY / EXPLORATORY.** All nine development tests passed in ordinary and optimized Python. Initial and optimized assessment archives matched byte for byte in all 12 files. The peak normalized live versus fine response discrepancy stayed below 2.46 × 10⁻⁷. No autonomous checkpoint lost free capital. Capital records include external pulses and resets. Both the original timing and replay timing are separate from the measured trajectories.

- Conditional proof `95fee636d00fdc897b4241ed0c1fdb78feae2f64`
- Pre-run lock `41712782512c57d955e517e171bd3fb51e5db885`
- Raw results `b7889717c132baf418c67741d5d3a79f35364935`
- Source bundle SHA-256 `c841646c632834a17d50ed018254f152442af26f7a736f7f3b6377b4810a9f3f`
- [Raw manifest](../../../results/geometry_of_number/directional/run/receipts.sha256) SHA-256 `ef5ca2766cf78dafe37415e29ee3053788cb152def6d62e438c1839bea2b5103`
