# Can a broad property class explain a pair score?

## Story Emerging from the Data

**PROVEN (Lean 4)** · A map could distinguish two physical states yet give every molecule in one state the same prediction. A comparison across states can reward that distinction. Within a state, a component shared by both final candidates cancels. For balanced groups of four, the contribution from the group means can be recovered from the signed scores alone.

## What cancels

**PROVEN (Lean 4)** · Let p and q be the predictions for two queries and a and b their corresponding candidate vectors, all in the same real inner product space. [PropertyMargin.lean](PropertyMargin.lean) defines M as the **sum** of the two correct-minus-alternative dot products. For any two prototype vectors u and v,

    M(p,q,a,b) = ⟨p − q, a − b⟩
               = M(p,q,u,v) + M(p,q,a − u,b − v).

If u = v, subtracting this shared vector from both candidates leaves M unchanged. Replacing both candidates with that vector ties each query. The prototype-only score differs from the full score by at most ‖p − q‖ ‖(a − u) − (b − v)‖. A positive prototype score exceeding this bound forces a positive sum. A positive sum can still include one wrong choice.

## Four queries in two groups

**PROVEN (Lean 4)** · For group A use predictions p₁, p₂ and targets a₁, a₂. For group B use q₁, q₂ and b₁, b₂. Write bars for arithmetic means of the two vectors in each group. The theorem `property_four_queries` gives

    (1/4) ∑ᵢ ∑ⱼ M(pᵢ,qⱼ,aᵢ,bⱼ)
      = ⟨p̄ − q̄, ā − b̄⟩ + (M(p₁,p₂,a₁,a₂) + M(q₁,q₂,b₁,b₂))/4.

For the [I5E](../../molecular_2d_orientation/README.md) convention, each pair score is M/2. If C averages those scores across the four cross-group pairs and W across the two within-group pairs, the difference 2C − W equals the inner product of the two group-mean differences. Each pair receives equal weight inside its comparison set.

This identity requires the same final predictions and targets in every pairing. Renormalizing after subtracting prototypes can change a contrast. The identity does not extend to the fraction of correct choices. Group means can capture many correlated features, so the formula alone cannot identify which property drives a measured effect.

## Replay

From the Platonic Manifolds root run `python3 -B experiments/molecular_2d_properties/lean/check.py`. The [checker](check.py) uses the prebuilt Foundation revision in the [receipt](receipt.json). Use `--foundation` to specify another checkout of the same revision. It checks the source digest and transitive axiom dependencies. Its scope is the real-vector identities and bounds.
