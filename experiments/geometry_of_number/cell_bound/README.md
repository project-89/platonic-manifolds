# Can opposition sustain a common bond strength?

Imagine each neighboring pair trying to face away from each other. The shape keeps the average amount of opposition below what a shared bond strength needs to cover its upkeep. Even the best arrangement falls short. Whenever the common strength is positive it must decrease.

Giving each pair its own strength changes the conclusion. Some pairs can cover their costs. At least one must still lose strength while all are positive. That pair may change over time. A useful next check is whether the remaining strong pairs support a lasting pattern after weaker ones fade.

## Technical Details & Receipts

### What the graph supplies

**ALGEBRAIC IDENTITY.** On the intact 600-cell let A be the adjacency, E the unordered edges and Q a real matrix with a unit vector at each of n vertices. For the opposed assignment define cᵢⱼ = −⟨Qᵢ,Qⱼ⟩. The [independent graph certificate](../cell_reference/README.md) gives degree 12 and minimum eigenvalue λ = 3−3√5. Summing the Rayleigh inequality over the columns gives

    tr(QᵀAQ) ≥ λ ‖Q‖²_F = λ n
    mean_E c = −tr(QᵀAQ)/(2|E|) ≤ −λ/12 = (√5−1)/4.

Equality is attained by taking the four conjugate coordinate columns in that certificate and dividing by two to make each row unit. This counts every edge once, including weak edges. A weighted mean, a changed support or a rewired graph requires its own bound. Lean below **assumes** the resulting inequality. The finite graph computation and Rayleigh argument are separate.

### What follows for the adaptive law

**PROVEN (Lean 4) under the stated premises.** [Opposition.lean](Opposition.lean) imports Foundation's actual `alignedCliffordCLR_SU2` from `UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds` and uses `R_SU2_pos` and `R_SU2_lt_half` from `CliffordMotherPrimitive`. For η > 0 and K > 0, use coordination r = 12 and the instantaneous unweighted mean c as input to the shared law.

    R(K) = I₂(2K)/I₁(2K),      0 < R(K) < K/2
    K′ = η (c R(K) − K/6)
       < −η (1/6 − (√5−1)/8) K < 0.

The proof first replaces c by its positive upper bound using R(K) > 0. Only then does it use R(K) < K/2. This order keeps the inequality valid even if c is negative.

- `margin_pos` proves strict positivity of the parenthesized rate.
- `drift_bound` proves the quantitative upper bound.
- `drift_neg` excludes any positive stationary shared strength.
- `local_edge_weakens` takes a nonempty finite edge set with the corresponding sum bound and positive individual strengths. At least one alignment is no greater than the ceiling, so some local drift is negative. This rules out a simultaneous equilibrium with all strengths positive.

**Scope.** The last result does not bound every individual drift or the mean strength drift in a heterogeneous system. The statements are instantaneous, with no claim about numerical integration, surviving subgraphs, convergence or selection of an arithmetic representation.

### Replay

With Python 3.10+ from the Platonic Manifolds root, set `FOUNDATION` to a prebuilt checkout pinned at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies the pin, source hashes and allowlisted axiom dependencies against the [receipt](receipt.json). It uses the prebuilt Lean environment without changing Foundation.

```sh
python3 -B experiments/geometry_of_number/cell_bound/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/cell_bound/check.py --foundation "$FOUNDATION"
```
