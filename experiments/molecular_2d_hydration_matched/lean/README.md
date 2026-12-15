# When does matching remove a scalar ordering shortcut?

## Story Emerging from the Data

**PROVEN (Lean 4)** · A tiny difference in calculated logP can still order every pair correctly. Giving equal total weight to pairs where the logP ordering agrees with the measured energy ordering and pairs where it reverses that ordering forces exactly half credit for any strictly monotone transformation of logP. This includes a ranker that chooses the direction from references and then uses that same direction on the whole test panel.

## What the proof assumes

**PROVEN (Lean 4)** · In [MatchedOrder.lean](MatchedOrder.lean) write the molecule with the lower measured target first in each pair. Let x and y be the two descriptor values in that order. The predicted order earns one point if the first predicted value is lower, zero if it is higher and half on an exact tie. The measured targets must have a strict order for this interpretation.

**PROVEN (Lean 4)** · For weights summing to one, let A be the total weight of pairs with x < y and B the total weight with y < x. The remaining weight belongs to descriptor ties. The per-pair identity in `scalarCredit_weight`, summed over the panel, gives

    Accuracy in the increasing direction = (1 + A − B) / 2
    Accuracy in the decreasing direction = (1 + B − A) / 2

The order identities `scalarCredit_increasing` and `scalarCredit_decreasing` hold for every strictly increasing and strictly decreasing function, respectively. The theorem `scalarCredit_balanced` proves the half-credit result under A = B. Nonnegative weights give the ordinary weighted accuracy interpretation. The algebra needs only normalization and balance.

**PROVEN (Lean 4)** · The construction in `scalarCredit_arbitrarily_close` takes any positive tolerance ε and sets y = x + ε/2 for every pair. Every gap is positive and below ε, yet the increasing ranker is always correct. This example concerns real numbers and imposes no claim about which molecules exist.

**Scope** · The result concerns exact order decisions. It does not bound continuous margins, a ranker that changes direction from pair to pair, nonmonotone transforms, mixtures of descriptors or numerical thresholds that treat unequal predictions as ties. Verifying the empirical weights and split remains a separate calculation.

## Replay

Run `python3 -B experiments/molecular_2d_hydration_matched/lean/check.py` from the Platonic Manifolds root. The [checker](check.py) reuses the molecular geometry verification code with the Foundation revision pinned in the [receipt](receipt.json). Supply `--foundation` to use another checkout of that revision with prebuilt dependencies. The check compares the source digest and every theorem's transitive axiom dependencies.
