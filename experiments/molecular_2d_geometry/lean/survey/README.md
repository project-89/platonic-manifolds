# What Foundation and coherence-core change for 2D molecules

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · The [largest E7c drop](../../README.md)
came when we changed the meaning of a match, ahead of the solver. A
molecule can match A directly, yet that evidence can increase B's
neighborhood score. We can distinguish those two effects using the
existing training graph, before settling a single oscillator.

**PROVEN (Lean 4)** · [Seven new results](Rank.lean) describe exact
ranking, screening and spectral properties. **HYPOTHESIS** · How much of
the measured loss they explain remains open. This review used no new
molecular outcomes. The [roadmap](../../../../docs/MOLECULAR_2D_ROADMAP.md)
carries the resulting tests forward.

## The first test in M2D-03

[Kernel construction](../../representations.py) zeros the diagonal of the
training block to remove self-matches. [The dense comparison](../../experiment.py)
uses those same rows as references. Let q contain a new molecule's direct
affinities to the training set. Let a and b be the unit reference profiles
for training molecules i and j. Direct ranking compares qᵢ and qⱼ.
Profile ranking compares q·a and q·b. Dividing both by the same positive
query norm preserves their order.

**PROVEN (Lean 4)** · With the reference rows fixed, increase qᵢ alone by
δ > 0. The direct margin grows by δ. Because aᵢ = 0, the profile margin
before the common division changes by −δ bᵢ. For bᵢ > 0 the two margins
move in opposite directions. A strict profile win for i flips to a strict
loss exactly when its original positive margin is smaller than δ bᵢ.
Equality produces a tie. See `profile_increment`, `opposing_margins` and
`profile_flip_iff`. This is a coordinate perturbation. A real change to
a molecule can move many coordinates together.

**PROVEN (Lean 4)** · `direct_term_margin` gives a control. Rank i by
q·a + α qᵢ and j by q·b + α qⱼ. When α ≥ bᵢ the new margin cannot
decrease under the same increase. Choosing α as the largest entry across
normalized training reference rows suffices for all competitors. This
uses the direct query coordinate after reference normalization. The
training graph retains its zero diagonal.

**HYPOTHESIS** · On the development folds compare direct, profile and
the combined score with that single training-only α. Keep direct scores
as the baseline. Repeat with a fixed permutation of the direct term
across the eligible references to test whether the identity of the
coordinate matters. Preserve all inputs and labels and record top-ten
turnover, cutoff ties, votes and class-balanced recall. Do not use the
term in constructing the graph or infer recovery of an intrinsic signal
from adding a strong baseline.

## Other tests from the proof inventory

**PROVEN (Lean 4)** applies only to the stated mathematical premises.
Every proposed experiment below is a **HYPOTHESIS**.

- **Can the chart express the original scores?** Core's
  `lean/EpisodeOperator.lean` proves `episode_operator_iff`,
  `episode_cap_iff` and `episode_residual_floor`. Stack training
  coordinates as columns X and their desired direct score vectors as
  columns Y. A linear decoder W with WX = Y exists exactly if every
  cancellation Xc = 0 also has Yc = 0. With ‖W‖ ≤ L the residual on c
  is at least ‖Yc‖ − L‖Xc‖. Use training-only unit contrasts, a fixed
  chart scale and predeclared L. A positive bound rules out exact linear
  recovery at that gain. A ranking or nonlinear readout can still work.
- **Is there a distinct radial signal?** Foundation's
  `Rung2_Matter_3D/MolecularFieldGeometry.lean` defines continuous
  Tanimoto and Hodgkin–Richards. For two nonzero vectors with norms
  r and s, the latter equals cosine times 2rs/(r²+s²).
  `continuous_similarity_order` proves identical weak orders for both
  indices on the same valid dot products. Count one unweighted ranking
  arm. Keep weighted votes separate, record zero vectors and compute
  radii before row normalization. RDKit counts use their own conventions.
- **Is the solver comparison fair?** At symmetric coupling, positive
  alignment and unit rows, `CoherenceCapitalPlatonicLohe.lean` relates the
  Capital gradient to a Lohe force at the same state. Check the tangent
  directions at the state-dependent coefficient with `gamma_mean=0`.
  [The Lohe implementation](../../../../zero_nn/nematic_lohe.py) defaults
  to 1. Compare mean-centering separately. A pointwise identity leaves
  fixed-coefficient trajectories and finite-time convergence open.
- **Which losses could narrower width force?** Use
  `spectral_waterfilling_global_minimizer` in Foundation's
  `SpectralLoheNystromDuality.lean` to record the exact energy gap to the
  trace relaxation on the full symmetric training operator, including
  stationary modes. Its premises include positive γ and the specified
  water-filling mass. Unit row norms and low rank constrain the solver
  beyond the relaxation. A positive gap alone cannot diagnose poor
  convergence. The new `frame_mass_bound` uses the Rung 2.4 Stiefel
  theorem with costs −sᵢ². For a sorted nonnegative spectrum, even a
  frame that mixes modes cannot capture more squared mass than the
  leading d modes. Predictive accuracy still needs a separate test.
- **Does CLR need the right edge at each step?** Core's
  `lean/AdaptiveBlock.lean` proves `pairing_obstruction` for its own
  response law. Foundation's `intensive_clr_three_term_identity` in
  `AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff.lean` applies to
  general responses. With equal weights on the current active edges
  and mean alignment as the macro value, the mean drift discrepancy
  splits into a covariance term and a nonlinear averaging term.
  Randomly permuting alignments on a fixed row before one update erases
  covariance in expectation and preserves the second term. Compare this
  intervention at every step with M2D-02's shuffle of final multipliers.
  Later states can diverge, so log both terms before each update.
- **Can we scale exact voting?** Core's `lean/ScaleRead.lean` proves
  conditional coarse radius decisions with fine fallback. The new
  `shortlist_covers_ties` handles top-k scores. If valid intervals cover
  every candidate, discard only an upper bound strictly below the kth
  largest lower bound. Recompute exact scores on survivors in original
  reference order. [Vote ties](../../../molecular_2d_scaling/sweep.py)
  depend on which tied class appears first. Check ordered parity and
  end-to-end cost, including interval computation. Without coverage of
  every candidate, use exhaustive scoring.
- **Which extra dimensions hurt?** The existing [EEG companion proofs](../../../zero_nn_eeg_manifold/lean_edges/FailureEdgeTheorems.lean)
  on projector error, distance inversion and hub competition motivate
  tracking k versus k+1 gaps, repeated winners and rank reversals across
  widths. Their noise and signal assumptions remain unverified here.

## What the checks cover

**PROVEN (Lean 4)** · The [original check](../README.md) covers 25 local
theorems, 28 selected Foundation declarations and 35 selected Core
declarations. This supplement preserves that snapshot. Counts below
overlap with it.

- Foundation `51563dcceec7d0ead0d256b61455e2529a331a12` on Rung 2.4.
  Re-running [gen_views](foundation.txt) from compiled imports reproduced
  both the registry and semantic bridge audit byte for byte. Of 3,302
  entries, 3,301 are marked proven and one legacy imported value,
  `Foundation.Rung1.K_BKT`, is marked assumed. It supplies no molecular
  premise here. The generator checks the allowed basis for every proven
  node and compares its axiom cache against ten native samples.
- The same registry and bridge files also matched on the two earlier
  Foundation revisions. [Rung 2.3](rung23.txt) at `6c11e65e3` is the
  molecular study's original dependency. [Core's dependency](core-pin.txt)
  is a different lineage. The three inventories overlap.
- Core `fe6cf40cce1350e2a32bbe45a7728be5f73e0b25` uses Foundation
  `43dc27a4ed687ed907223b62d27a88b3590e06dd`. [Public check](core.txt)
  matched Core's own verification list, 669 Core declarations and 20
  upstream references across 94 source modules. All sources on Core main
  `4072ca68` are present unchanged. Its 601 checks passed as a subset.
  Core imports use its existing compiled objects except Observability,
  which was elaborated from source.
- [Companion check](companions.txt) elaborated 107 additional Core
  declarations from 18 files in examples, production, transport and self.
  The check combines bodies in import order in one Lean invocation.
  It does not exercise the original module packaging or runtime.
- [Rank check](rank.txt) elaborated seven new theorems against Rung 2.4.
  The local molecular total is now 32 across the two snapshots. The EEG
  source was inspected with its [existing receipt](../../../zero_nn_eeg_manifold/lean_edges/LEAN_BUILD_AXIOM_RECEIPT.txt).
  The survey does not rebuild the entire ecosystem, prove any experiment
  or certify numerical conformance of the molecular pipeline.

### Reproduce

[Receipt hashes](receipts.sha256) · [Check script](replay.py)

Use the three pinned checkouts above and Lean 4.31.0-rc1 with prebuilt
dependencies and the Foundation generator. From Platonic Manifolds run

```sh
d=experiments/molecular_2d_geometry/lean/survey
python3 -B "$d/replay.py"
python3 -B "$d/replay.py" --live
python3 -B "$d/replay.py" --older-registries
```

The default checks source pins, names, receipts and allowed dependencies.
The live option repeats the Lean invocations and regenerates the Rung 2.4
registry in scratch space. The last command regenerates the two earlier
registries and requires the Rung 2.3 checkout as well. Use `--core`,
`--core-foundation`, `--rung24` and `--rung23` to select checkout paths.
