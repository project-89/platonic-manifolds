# M2D-03A · Does direct evidence help its own reference?

**PRELIMINARY / EXPLORATORY** · 14 December 2026. The inspection of M2D-02
motivated this development experiment. No fresh outcomes or claim of
molecular generalization. The [seven Lean results](../molecular_2d_geometry/lean/survey/README.md)
concern exact rankings and recoverability under explicit premises.

## Decision before measurement

**HYPOTHESIS** · Returning direct evidence to its own reference improves
E7c profile voting with 128 available labels. The primary contrast is
combined minus profile. Compare combined minus direct and combined minus
permuted on the same queries. If any of those three paired ranges includes
zero or is negative, do not call the combination a clear improvement over
the controls. Keep all arms regardless. Report both inputs and label
budgets. No parameter tuning, multiple-testing inference, p-values or
selection into M2D-03B. A positive result would still need new families.
This is a static diagnostic before the adaptive tests in M2D-05.

## Locked comparison

- Keep all [M2D-02](../molecular_2d_geometry/PROTOCOL.md) splits and its
  structure-only kernels for E7c and 2D atom pairs. No new data. Replay
  the manifests, all 15 ordered partitions and the intact group assignment
  for 1,011 molecules in 469 groups. Each fold has 768 training structures
  in each draw, with the first 128 or all 768 supplying labels. No label
  enters a representation. Leave the training diagonal zero. Keep every
  held-out row and every missed class.
- Direct scores are the full raw query row restricted to eligible voters.
  Unit-normalize training rows A and queries q over all training columns.
  Profile scores are q Aᵀ. Combined adds αq to that score, where α is the
  single largest entry of A. Permuted adds αq with coordinates reassigned
  only within the eligible pool. Use one default_rng([seed,m,3]) permutation
  per fold, draw and label count, shared across queries and inputs. Keep
  training features unchanged. The direct coordinate can carry useful
  information by itself. This test cannot establish a geometric advantage.
- For each direct top-ten member i measure its zero-based rank under
  profile scoring, then subtract qᵢ A[:,i] from all profile scores for
  that candidate alone. Its own score stays fixed. Count how many lost
  members reach the top ten under their separate masks. Use stable order
  at equality. No joint repaired neighborhood or new vote is implied.
- Check the inherited top-25 graph cutoff by reversing the order of
  candidate columns for argpartition and restoring the original column
  positions before profile normalization and scoring. Compare sparse votes
  for the two orders. Report exact cutoff ties and support changes across
  query and reference rows. Separately reverse the voting order within
  each label pool on fixed score matrices. This tests the effect of ties
  at any rank, including ties between classes. Require exact agreement with
  archived direct, dense and original sparse decisions and neighbor retention.
- Main readout is stable unweighted 10-NN with closest tied class first.
  Secondary historical vote uses argpartition(k−1) and sums scores floored
  at 10⁻⁶ within class, lowest class index on ties. It can use a different
  tied set. Average out-of-fold macro recall across three draws, with
  the original strict subset separately. Reuse 4,000 paired component
  resamples of fixed weights and predictions (20261214). Ranges omit
  refitting and simultaneous coverage. Archive ordered top tens, predictions,
  cutoff ties, ranks, permutations, counts and training diagnostics.
- Core bound on training rows only. Rescale the chart X and raw similarity
  target Y separately to unit RMS row norm. For linear decoders of operator
  norm ≤ 1 report the largest positive part of
  (‖Yᵢ−Yⱼ‖ − ‖Xᵢ−Xⱼ‖)/√2 over training pairs. This is a lower bound on
  operator residual, with no implied error in nearest-neighbor voting.
- Lock a clean commit. Use one BLAS thread per process and two independent
  executions. Compare deterministic records and summaries byte for byte.
  Keep time and memory logs outside the deterministic comparison.
