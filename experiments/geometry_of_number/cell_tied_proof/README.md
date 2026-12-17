# What a common strength can change

Can every connection share a changing strength and still build free coherence capital? Yes, if the spins follow the projected alignment field and each bond pays the stated upkeep. When the spins move toward better agreement and when the common strength adjusts, each motion contributes a nonnegative amount to the total rate.

There is an important limit. A common positive strength changes the speed along the spin path. The pattern of which sites agree and which oppose determines its direction. A fair comparison with a fixed strength should also match the distance advanced on the spin clock. Independently changing strengths can turn the field and require a separate test.

## Technical Details & Receipts

**PROVEN (Lean 4) under stated premises.** [CellTied.lean](CellTied.lean) imports Foundation's `alignedCliffordCLR_SU2`. Let c(t) be the mean signed alignment over m unordered bonds on a fixed regular graph of degree r. Let U be differentiable at current shared strength K > 0 with slope 2K/(r R(K)), where R is Foundation's `R_SU2`. For r, η > 0 assume

    K' = η (c R(K) − 2K/r)
    F  = m (K c − U(K)).

Then `capital_rate` gives

    F' = m K c' + m (K')² / (η R(K)).

The result uses the mean alignment and charges every bond once. The theorem `ascent` gives F' ≥ 0 for m ≥ 0 and c' ≥ 0, even if c < 0. These are instantaneous statements, conditional on derivatives.

**ALGEBRAIC IDENTITY.** For fixed symmetric signs S, unit spins qᵢ, velocities wᵢ and unnormalized local fields hᵢ = Σⱼ Sᵢⱼ qⱼ, differentiating m c = Σᵢ<ⱼ Sᵢⱼ ⟨qᵢ,qⱼ⟩ gives m c' = Σᵢ ⟨hᵢ,wᵢ⟩. With tangent velocities satisfying r wᵢ = K hᵢ − ⟨qᵢ,K hᵢ⟩ qᵢ, summing the site identity `tangent_work` gives m K c' = r Σᵢ ‖wᵢ‖² ≥ 0. Lean checks the site identity. The graph differentiation is supplied separately here.

**PROVEN (Lean 4) under stated premises.** `scaled_field` factors K out of the tangent projection. `spin_clock` proves by the chain rule that for a unit-strength spin solution x and a clock with τ' = K, x(τ(t)) has the required scaled velocity. For K positive time runs forward. Reaching a given point requires accumulating enough clock time. The proof assumes a solution and a clock. It gives no guarantee of unbounded clock time, discrete solver equivalence, convergence, sign selection or improved recovery.

### Replay

Set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. From the Platonic Manifolds root run

```sh
d=experiments/geometry_of_number/cell_tied_proof
python3 -B "$d/check.py" --foundation "$FOUNDATION"
python3 -B -O "$d/check.py" --foundation "$FOUNDATION"
```

The [checker](check.py) verifies the source hash, upstream pins and Lean axiom dependencies against the [receipt](receipt.json). Foundation remains unchanged.
