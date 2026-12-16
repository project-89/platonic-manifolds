# Why an anonymous basis can preserve the ingredients

A map can scramble every compass direction and still preserve all the ways to combine numbers. We asked what the map has to keep. Provided it represents exactly the assignments allowed by the product table, each row is a common linear transformation of the hidden counts. Different inventories remain distinguishable when each individual ingredient occurs in the sample. This lets us look for the ingredients without first having to choose a privileged orientation.

## Technical Details & Receipts

**PROVEN (Lean 4) · Conditional representation.** [AdditiveView.lean](AdditiveView.lean) uses finite real matrices. Let B contain the supplied constraints. Write X for the hidden count matrix, g for a site with each unit inventory, and P for the observation matrix. P can have redundant columns. The required hypotheses are

- X at g(i) equals the i-th standard basis vector for every i.
- The columns of X span exactly the kernel of B.
- The columns of P span exactly the same space.

The second premise is substantive. A true multiplication table may have many missing entries and admit more real additive assignments than the exponent columns span.

**PROVEN (Lean 4).** `gram_kernel` proves ker(BᵀB) = ker(B). The linear map `mix` sends each vector x to the sum of observed rows P at the generators, weighted by x. It is a theoretical witness constructed with the answer key. `pairing` identifies what happens when this sum is tested against a probe. `representation` proves that the map is injective and sends X at every site to the corresponding row of P. The first conclusion follows by testing a hypothetical collision against observations reproducing each column of X. The second follows because every observed assignment is a combination of the columns of X.

The [combined theorem](../prime_endpoint/README.md) uses this witness to justify a test defined entirely on observed rows. This file leaves nonnegativity, integral counts and the dynamical origin of P to separate arguments.

### Replay

The [checker](check.py) uses Mathlib in the pinned prebuilt Foundation environment and compares all axiom dependencies to the [receipt](receipt.json). Follow the [combined replay](../prime_endpoint/README.md) or run the individual command from the repository root.

```sh
python3 -B experiments/geometry_of_number/additive_view/check.py --foundation "$FOUNDATION"
```
