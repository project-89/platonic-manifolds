# Which opposing connections can pay for themselves?

Opposing everyone sounds like a direct way to avoid collapse. It spreads a small reward over too many connections. Even if the arrows balance perfectly, a strength shared by all those connections must fade under the specified law.

There is a useful alternative. Leave the original neighbors out of that crowd. Now the network can earn more by putting close neighbors together while keeping the whole group balanced. If the arrows reach the original shape, the reward suffices to maintain a positive common strength. Pairing neighbors with their opposites also clears the threshold. This calculation leaves open which arrangement the dynamics actually reach.

## Technical Details & Receipts

**PROVEN (Lean 4) under premises.** [Survival.lean](Survival.lean) imports the [central Clifford bond calculation](../cell_penalty_proof/Penalty.lean) and Foundation's aligned SU(2) drift. Use r for coordination, c for mean signed alignment, η>0 for mobility and k>0 for a common strength. With R(k)=I₂(2k)/I₁(2k), the drift is η[c R(k)−2k/r]. Since 0<R(k)<k/2, the lemma dilution shows that c≤1/r implies k̇<−3ηk/(2r), including negative c. The theorem complete_decay supplies that premise on the complete opposing graph at r=n−1 for every unit spin arrangement. This is instantaneously strict. Along a positive differentiable solution, multiplying by exp(3ηt/(2r)) gives the exponential upper bound. This last integration step is by hand.

**PROVEN (Lean 4) under premises.** The theorem complement_reward gives the identity for ordered gains and complement_nonneg gives admissibility. For a binary simple graph A, set the per-orientation gain of an occupied bond in the primitive to K/2 so an unordered edge counts once. Let Off denote all distinct pairs. The opposed reward on Off−A becomes

    F_align = K Σ_{i<j, Aᵢⱼ=1} ⟨qᵢ,qⱼ⟩ − (K/2) ‖Σᵢ qᵢ‖² + nK/2.

**ALGEBRAIC IDENTITY.** Each qᵢ has unit norm. The corresponding R-V1 penalty coefficient is β=nK/D=10K at n=120 and original degree D=12. This recovers the functional form, with an evolving coefficient. R-V1 used β=6 independently. In particular nK/2 is constant in the spins but contributes to the K derivative. The signed network pays the upkeep of its actual 107 links per site. The original graph pays for 12. The motion divides by each actual degree. This is not an equivalence of complete dynamical systems.

**ALGEBRAIC IDENTITY.** Write Q for the unit-row smooth reference and λ=3+3√5. The [integer construction](../cell_reference/README.md) gives AQ=λQ with zero column sums. Hence (A−Off)Q=(1+λ)Q. For the paired graph with AP using the neighbors of each partner, PQ=−Q gives (A−AP)Q=2λQ. Dividing the signed eigenvalue by the absolute degree gives the mean c in each case. The graph and antipode premises are checked separately in [the reference and transport tests](../cell_transport/test_transport.py).

**PROVEN (Lean 4) under these scalar alignment premises.** The theorems complement_survives and smooth_survives invoke the actual Foundation positive-root criterion with r=107, c=(4+3√5)/107 and r=24, c=(1+√5)/4 respectively. At those constant alignments, each scalar drift has exactly one positive zero. This does not establish arrival, stability of all spin modes, survival of independently varying gains or self-organization of transports.

### Replay

Set FOUNDATION to the prebuilt Foundation checkout at e8c700f5854039655f18c672d0daee133d08f711. Run from the Platonic Manifolds root.

```sh
python3 -B -O experiments/geometry_of_number/cell_survival_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) builds the local penalty input in a temporary directory and compares toolchain, upstream and local digests and axiom sets with the [receipt](receipt.json). Foundation remains unchanged.
