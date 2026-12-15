# What does a longer predicted difference tell us?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Two predictions can move farther apart and both become wrong. Only their separation along the fixed difference between the two targets contributes to their summed signed margin. This mathematical observation was formalized after the I5D run.

## Direction and radius

**PROVEN (Lean 4)** · Let p and q be the predictions for targets a and b, respectively. Write d = a − b. The first two results in [PairRotation.lean](PairRotation.lean) give

    ⟨p, d⟩ + ⟨q, −d⟩ = ⟨p − q, d⟩
    r⟨p, d⟩ + s⟨q, −d⟩ = ⟨r p − s q, d⟩.

For nonzero raw predictions x and y, take r = ‖x‖, s = ‖y‖, p = x/r and q = y/s. The restoration and imbalance results give

    ⟨x − y, d⟩ = (r + s)/2 · ⟨p − q, d⟩ + (r − s)/2 · ⟨p + q, d⟩.

These are sums over the two donor roles. Divide by two for means. A positive sum alone cannot certify that both individual margins are positive.

**PROVEN (Lean 4)** · Fix orthonormal targets u and v. The theorem `pair_longer_reversal` takes unit predictions (u, v), then (v, −v). Squared separation rises from 2 to 4. Each individual margin falls from +1 to −1. This construction compares two prediction pairs in the same target space. It imposes no particular fitting procedure. A single common orthogonal rotation would preserve separation.

## Replay

Run `python3 -B experiments/molecular_2d_differences/lean/rotation_check.py` from the leaf root. The [checker](rotation_check.py) verifies the five declarations and their axiom dependencies against the [receipt](rotation_receipt.json). Empirical scores and the frequency or cause of reversals are outside its scope.
