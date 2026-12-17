# What the graph already supplies

Does the clock in the Field Calculator single out a special family of waves? On this graph, with the specified starting rule, yes. The waves that come back on schedule are exactly the family in question.

There is a catch for the settling experiment. Half the family changes as gently as possible between neighbors once the uniform pattern is set aside. The other half changes as strongly as possible. Neighbor agreement alone may favor the gentle half. Check both halves separately and keep track of how much variation survives.

This calculation concerns the fixed graph used for scoring. It cannot establish that a living system selects these waves, chooses a unit or performs arithmetic.

## Technical Details & Receipts

**ALGEBRAIC IDENTITY · Independent reference.** [cell.py](cell.py) constructs the graph and the rational projector. [test_cell.py](test_cell.py) verifies the identities with integer arithmetic. These finite checks are separate from formal Lean proofs. No simulation, fitting, spectral tolerances or external code is required.

### Coordinates and edges

Use the [standard radius-two coordinates](https://mathworld.wolfram.com/600-Cell.html). Put φ = (1+√5)/2 and ψ = 1−φ. The rows of V = X+φY are the 8 signed axis points of length 2, the 16 sign choices of (1,1,1,1) and the 96 even permutations and sign choices of (φ,1,φ−1,0). X and Y have integer entries. The squared edge length is (2/φ)², so neighbors have dot product 2φ. Computing the two integer coefficients of each inner product gives a symmetric binary adjacency A with 12 neighbors per vertex and 720 edges.

The [Field Calculator specification](https://github.com/vfd-org/vfd-field-calculator/blob/main/docs/SCIENCE.md) motivates T = A/6 and W = ker(T²−T−I). Only `adjacency()` is needed as graph input. The hidden coordinates and `projector()` are for analysis.

### Two real branches

**ALGEBRAIC IDENTITY.** The exact checks give

    XᵀX = 72I,   YᵀY = 48I,   XᵀY = −24I,
    AX = 6Y,     AY = 6(X + Y).

For either r in {φ,ψ}, define Vᵣ = X+rY. Substitution of r²=r+1 gives AVᵣ = 6rVᵣ and VᵣᵀVᵣ = 120I. Symmetry of A makes the two column spaces orthogonal. Thus each branch supplies four independent columns. Over the reals the two gains of T on these columns are φ and ψ respectively. Applying φ as an element of a rational number field corresponds to the combined operator.

If VVᵀ = G + φH, then the sum of the two outer products is N = 2G + H. The function `projector()` returns (N,120). The tests verify Nᵀ=N, N²=120N, tr(N)=960 and (A²−6A−36I)N=0. Thus N/120 is a rank-eight orthogonal projector into W.

### The complement and both extremes

**ALGEBRAIC IDENTITY.** The independent integer certificate is

    R(A)(120I−N) = 0
    R(z) = (z+3)(z+2)z(z−3)(z−12)(z²−4z−16).

Every eigenvalue of A on the orthogonal complement therefore lies among −3, −2, 0, 3, 12 and 2±2√5. None solves z²−6z−36=0. This establishes exact nullity 8 and multiplicity 4 per real root. The graph is connected since each vertex can be reached by edge paths on a convex polytope. Hence 12 is the uniform eigenvalue alone. The inequalities

    3−3√5 < −3 < 2−2√5,    2+2√5 < 3+3√5 < 12

put the conjugate branch at the absolute minimum and the positive branch at the largest nonuniform eigenvalue. Neither branch nor any complementary mode solves z²+6z−36=0. Thus T²+T−I is invertible here.

### No other returns at ten steps

**ALGEBRAIC IDENTITY.** For the [specified wave clock](https://github.com/vfd-org/vfd-field-calculator/blob/main/src/engine/dynamics.ts), x₀=w, x₁=Tw and xₖ₊₂=Txₖ₊₁−xₖ. Writing xₖ=Sₖ(T)w gives S₀=1, S₁=t and Sₖ₊₂=tSₖ₊₁−Sₖ. Expanding,

    S₁₀(t)−1 = t¹⁰−9t⁸+28t⁶−35t⁴+15t²−2
             = (t²−t−1)(t²+t−1)(t⁶−6t⁴+9t²−2).

The tests evaluate 6¹⁰(S₁₀(z/6)−1) at the five candidate integer roots of R and reduce it modulo each irreducible quadratic in the spectrum. It vanishes precisely on the target roots. Consequently even x₁₀=x₀ alone implies w ∈ W on this graph. Conversely on W the first six terms are w, Tw, Tw, w, 0, −w and the next term is −Tw. Both initial frames recur at steps 10 and 11. A changed graph, changed clock or different initial velocity requires a separate check.

### Replay

Run from the Platonic Manifolds root with Python and NumPy.

```sh
python3 -B -m unittest experiments.geometry_of_number.cell_reference.test_cell
python3 -B -O -m unittest experiments.geometry_of_number.cell_reference.test_cell
```

The matrix products use signed 64-bit integers. In the complement check the starting absolute row sum is below 1,100, each linear factor multiplies its bound by at most 24 and the final quadratic by at most 208. The degree-ten polynomial evaluation has absolute sum below 10¹⁴ at the tested integers. Both bounds fit exactly.
