# What moves when every product still agrees?

## Story Emerging from the Data

Imagine every clock pointing straight up. Choose a prime and turn each hand according to how many copies of that prime its number contains. Watching a hand move now reveals the count, even though the starting picture gave no clue. Meanwhile the observer checking multiplication sees no change at all. The hands move together in precisely the way that keeps every check fixed.

The distinction comes from how we chose to move the hands. A harder test would hide the prime counts and ask what happens when we nudge a single clock. A clock that must return home after a fixed number of equal steps poses another limit. Its step cannot vary smoothly while keeping that promise.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [PhaseResponse.lean](PhaseResponse.lean) works in the namespace `GeometryOfNumber`.

- `probePhase_tangent` differentiates $z(s)=z\exp(i m s)$ at real $s=0$. The tangent is $i m z$ for any complex $z$ and real $m$.
- `probePhase_recover` proves $-i\bar z z'(0)=m$ when $|z|=1$. In particular, setting $m=v_p(n)$ recovers the supplied prime multiplicity even at $z=1$.
- `probePhase_triad` proves $\bar c a b$ stays fixed for every real probe strength when the speeds at $a,b,c$ are $x,y,x+y$. This holds for arbitrary complex starting values, including imperfect products.
- `probePhase_factorization` specializes that result to the column at $p$ in the prime factorizations of positive integers $u,v,uv$. It uses mathlib's `Nat.factorization_mul`. For prime $p$ the column gives the multiplicities.
- `closed_step_tangent_zero` proves $u'(s)=0$ at any differentiability point of a complex path satisfying $u(t)^n=1$ for all real $t$ and fixed positive integer $n$. The [earlier cycle](../clifford_cycle/README.md) admits distinct exact steps. Every differentiable path through these allowed steps has zero tangent.

**PROVEN (Lean 4)** · [Impulse.lean](Impulse.lean) instead lets the observer perturb single sites. B has one signed row per visible product. A real vector v is additive if Bv = 0. The endpoint assumptions concern signed responses on unwrapped phases, without an extra reference force.

- `impulse_invariant` preserves the dot product with v in every change x ↦ x − Bᵀy. Forces and bond strengths can change the edge coefficients y.
- `additive_impulse_fixed` shows that such a change between two additive vectors is zero.
- `impulse_rows_iff` treats a matrix P with one response column per impulse. Suppose BPx = 0 and Px = x − Bᵀy for some y for each x. Then rᵀP vanishes exactly when rᵀv vanishes for every additive v. This applies to a proposed product row, including a square. It does not show that a solver reaches these endpoints.
- `single_product_impulse` gives (2,−1,1)/3 after a unit impulse at A and signed correction on A × B = C. `power_chain_impulse` gives (1,2,3)/14 after the same impulse with A × A = B and A × B = C. The rule counts repeated roles. Both require exact additive endpoints.

**PROVEN (Lean 4)** · [Readout.lean](Readout.lean) checks a measurement on a snapshot.

- `normalized_probe_deriv` differentiates (a+tb)/(m+tn) for positive baseline mass m at t = 0.
- `siteRead_uniform`, `first_site_read` and `same_read_opposite_response` show that opposite preferences on a directed triangle give the very same uniform output for a uniform input. Moving a little input mass between the same sites gives opposite derivatives at the remaining site. This is a constructed possibility with imposed weights. It leaves open how a history could create or use those weights.

The [response chapter](../../../docs/geometry_of_number/RESPONSE.md) derives the linearized motion and discusses its timing. The [original phase receipt](phase_only.json) predates the impulse file. Count its statements only once via the combined receipt.

**HYPOTHESIS** · A living system receiving only local perturbations may reveal useful arithmetic structure. The theorems prescribe the perturbation path or the closure condition. They establish neither the discovery of independent prime directions nor a mechanism for retaining a history.

### Replay

**PROVEN (Lean 4)** · From the Platonic Manifolds root with the pinned Lean toolchain and prebuilt mathlib in the sibling Foundation checkout, run

```sh
python3 -B experiments/geometry_of_number/response/check.py
```

The [checker](check.py) uses the [shared verifier](../lean/check.py) to check the axiom dependencies and compare the [receipt](receipt.json). For a different local checkout use `--foundation`.
