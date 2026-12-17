# Why the arrows must turn

Follow the alignment instructions around a loop that reverses your arrow when you get back. At least one instruction must be imperfectly satisfied. If all links have the same positive strength, how much agreement can the loop still earn? There is a sharp ceiling. The best arrangement shares the unavoidable turn equally along the whole loop.

This conclusion concerns the best possible alignment. Whether motion reaches it, whether the strengths stay equal, and what supplied the reversals are separate questions.

## Technical Details & Receipts

**PROVEN (Lean 4) under premises.** [CellCycle.lean](CellCycle.lean) treats one real coordinate on a pentagon with four ordinary links and one closing reversal. Let h²=h+1 with h>1. Put q=(a,b,c,d,e), extend by qᵢ₊₅=−qᵢ, and define

    N = Σᵢ qᵢ²
    L = ab + bc + cd + de − ea
    t = a − b + c − d + e
    rᵢ = qᵢ₋₁ + qᵢ₊₁ − h qᵢ.

Using sums over i from 0 through 4, the checked identities and inequalities are

    Σᵢ (−1)ⁱ rᵢ = −(h+2)t
    Σᵢ rᵢ² ≥ (h+1)t²
    Σᵢ rᵢ² − t² = (2h−1)(h N − 2L)
    2L ≤ h N, with equality exactly when Σᵢ rᵢ² = 0.

The inequality uses the squared alternating sum bound on five real numbers and (h+2)²=5(h+1). There is no numerical spectral approximation.

**ALGEBRAIC IDENTITY · Extension by hand.** The [Clifford bond calculation](../cell_penalty_proof/README.md) gives signed inner products. Flipping the sign of successive spins absorbs the edge signs on any path, leaving just the closing sign equal to the product around the loop. Sum the scalar bound over coordinates of unit spins. N now sums to 5, so the mean signed inner product is at most h/2. Equality requires qᵢ₋₁+qᵢ₊₁=h qᵢ at every vertex in the chosen frame. Taking inner products with qᵢ shows successive signed agreements add to h. Since the cycle has odd length all must equal h/2. A planar unit vector turning by π/5 on each step attains this value because cos(π/5)=h/2 and the fifth step reaches the reversed initial vector.

For links of a common positive strength, multiplying this comparison by the strength preserves the bound. Maintenance depending only on the strength cancels at fixed strength. Averaging over a graph requires separately checking the coverage of links by such cycles. The Lean file makes no assumptions about the rest of the graph, spin dynamics or changing gains.

### Replay

With FOUNDATION set to the prebuilt checkout at e8c700f5854039655f18c672d0daee133d08f711, run from the Platonic Manifolds root.

```sh
d=experiments/geometry_of_number/cell_cycle_proof
python3 -B "$d/check.py" --foundation "$FOUNDATION"
python3 -B -O "$d/check.py" --foundation "$FOUNDATION"
```

The [checker](check.py) compares the upstream toolchain and mathlib pin, proof digest and axiom dependencies with the [receipt](receipt.json).
