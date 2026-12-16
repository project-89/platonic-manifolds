# Can perfect agreement hide the loss of distinctions?

## Story Emerging from the Data

Imagine repeatedly doubling a quantity in an arithmetic world that wraps around. After a few steps you return to your starting point. We ask the oscillator for each quantity to record a turn of a clock. Combining two quantities should compose their turns.

The rule admits a surprising ambiguity. Every hand can stay at the top, or the hands can spread evenly around the clock. Each product earns perfect agreement in both arrangements. Even away from perfect agreement, a coordinated change of the hands leaves every local product check unchanged. A bond that adjusts using only that check receives the same signal.

Arithmetic also gives a route to differentiation. When the return period is prime, the slightest requirement that an exact step actually move forces every position before the return to be distinct. What supplies that requirement in a living system? A useful test would give the observer a way to distinguish a change from doing nothing, while withholding the desired angles. We could then measure its predictions for unseen actions.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [Triangle](Triangle.lean) · [Prime cycles](Prime.lean) · [Proof receipt](receipt.json). The [interactive illustration](clock.html) displays exact identities using rounded floating-point values. It illustrates the theorem and does not simulate a settling trajectory.

### From product to Clifford bond

**PROVEN (Lean 4)** · For complex states a, b, c, substitute the first operand into the link slot, the result into the receiving slot and the second operand into the sending slot. Using Foundation's actual definitions, `productBond_eq_triad` and `productBond_eq_real` give

$$
\operatorname{cliffordBond}_{02}(a,c,b)
=\operatorname{Re}(\operatorname{triTerm}(1,c,a,b))
=\operatorname{Re}(\bar c\,a b).
$$

The embedding is `complexToCl02` in `Foundation/Rung0_Substrate/CliffordMotherPrimitive.lean`. The imaginary unit is represented by a real Clifford bivector squaring to −1. For unit phases the score is the cosine of the two operand angles added together minus the result angle. We impose this representation of multiplication. Multiplying phases adds angles and never requires multiplying arbitrary angle lifts.

**PROVEN (Lean 4)** · `productBond_rephase` holds for arbitrary current states. Replace (a, b, c) by (xa, yb, zc) whenever xy = z and the complex multiplier z is unit length. The extra factor is exactly conjugate(z)xy = 1. Thus the same statement holds simultaneously over a table whenever the multipliers respect every product. The implementation checks the consequence for each bond in `productBond_drift_rephase` and the whole example in `triangle_rephase`. At matched strength K, maintenance function U, rate η and coordination r, the contribution K times the score minus U(K) and the instantaneous Foundation `alignedCliffordCLR_U1` drift are equal. The result also covers unsolved configurations.

### How much shape does arithmetic force?

**PROVEN (Lean 4)** · The residues 1, 2, 4 modulo 7 form a multiplicative group of order 3. Index them by powers of 2 with indices in Fin 3. The product table becomes addition of indices modulo 3. Represent index j by u^j for a unit complex u satisfying u³ = 1. All 9 products have perfect Clifford bond score. The unit step u = 1 gives coincidence. Every other allowed u yields unit vectors with mutual dot products −1/2. The witness u = (−1 + i√3)/2 gives the triangle. For the real uncentered Gram matrix, Foundation's `participationRatio` equals 1 for coincidence and 2 for the witness.

**PROVEN (Lean 4)** · `prime_cycle_separation` works in any monoid. Given a prime p, g^p = 1 and g ≠ 1, the order is p and distinct indices before the return give distinct powers. The ambient multiplication may be noncommutative. A single generator still produces a cyclic subgroup. `closed_phase_sum_zero` proves that a nontrivial closed complex cycle sums to zero even when its period is composite. A composite period can repeat a shorter cycle. Neither result supplies a nonidentity step.

### What the distinction means

**ALGEBRAIC IDENTITY** · The [research charter](../../../docs/GEOMETRY_OF_NUMBER.md) uses the mother repository's current free capital, weighted agreement less maintenance. Its spectral measure of effective dimension is a separate observable. Here the agreement uses an arithmetic triple. Replacing it by raw pairwise dot products would change the question. Comparing untransported vectors assumes common axes. Their spread can change under the allowed rephasing, so independent local frames require an operational reference before we can interpret spread as a physical distinction. The example can have perfect product transport with trivial loop return. There is no inference to nonzero holonomy.

**HYPOTHESIS** · A future settlement experiment can compare product-only dynamics to the same dynamics with an independently motivated ability to distinguish a generator action from the identity. Do not prescribe equilateral angles. Measure whether nontrivial steps survive, whether held-out actions are distinguishable and whether phase spread generalizes across new cycles. A full drive, an arbitrary preference for spread and an observer's fixed frame can all insert information. Account for their effects separately. Include frozen and reassigned bonds as controls.

**Scope.** This is a score and instantaneous coupling identity. When a link is a state, its derivatives enter the forces as well. Include repeated operands with multiplicity. The underlying triad derivative lives in `Foundation/Rung0_Substrate/SpineTriad.lean`. No trajectory, convergence, stability, joint ascent for a new dynamical system, origin of the CLR response, universal optimal complexity or reconstruction of ordinary magnitude follows here. This exercise uses a deliberately chosen finite arithmetic group.

### Replay

**PROVEN (Lean 4)** · From the Platonic Manifolds root, with the pinned Foundation checkout and prebuilt dependencies available, run

```sh
python3 -B experiments/geometry_of_number/clifford_cycle/check.py
```

The optional `--foundation` argument points to that checkout. The checker pins Foundation, mathlib and the toolchain, verifies the 15 declarations with Lean, checks axiom dependencies against propext, Classical.choice and Quot.sound and compares the full proof receipt. It uses existing compiled dependencies without rebuilding Foundation. Receipt SHA-256 `5332724404c945f7256827c53cb34e9b24145b801f6f6fc0fbfe17336bf606cf`.
