# How a mirror link suppresses collective agreement

Suppose every site has a partner. For each neighbor, reward alignment with the neighbor and opposition to the neighbor’s partner with equal weight. Does that combination give us a reason to preserve differences?

**Yes, under a symmetry condition.** The parts shared by partners cancel from the score. What survives is the ordinary alignment of the differences between partners. A crowd in complete agreement spends all its available signal on the part that cancels. With fixed total signal and a positive upper bound on the alignment per unit of difference, any shared motion costs room under that ceiling.

The choice to pair sites and supply opposite transports is an input. The calculation leaves open whether a physical system will select these links, keep their strengths matched or reach the best arrangement.

## Technical Details & Receipts

**PROVEN (Lean 4) under stated premises.** [CellMirror.lean](CellMirror.lean) proves the following identities and bound for real inner product spaces. Use a nonempty finite set of n sites, an involutive permutation P and real weights satisfying A(Pi,Pj)=A(i,j). The lift works without a regularity condition. Fixed points of P are allowed.

Write

    L_A(q) = Σᵢⱼ Aᵢⱼ ⟨qᵢ,qⱼ⟩       H(q) = Σᵢ ‖qᵢ‖²
    Sᵢⱼ = Aᵢⱼ − Aᵢ,Pj
    yᵢ = (qᵢ−q_Pi)/2               eᵢ = (qᵢ+q_Pi)/2
    m = (Σᵢ qᵢ)/n                    fᵢ = eᵢ−m.

All alignment sums are ordered. The weights encode a matched pair of channels through each original edge. Any common positive gain has been factored out.

### What the sign changes

**PROVEN (Lean 4).** Theorems `signed_as_bonds`, `signed_lift`, `align_split`, `power_split`, `sum_diff` and `sum_same` give

    L_S(q) = Σᵢⱼ Aᵢⱼ ⟨qᵢ,qⱼ−q_Pj⟩ = 2 L_A(y)
    L_A(q) = L_A(e) + L_A(y)
    H(q) = H(e) + H(y)
    Σᵢ yᵢ = 0,    Σᵢ eᵢ = Σᵢ qᵢ.

The first identity follows by relabeling the second index. Simultaneously exchanging both ends of every bond gives the same sum. Averaging the two expressions isolates y on the first end as well. Independently evolving unmatched gains need not obey these equalities.

### Exact comparison with the earlier penalty

**PROVEN (Lean 4).** Theorems `regular_center` and `difference` assume every row and column sum of A equals d. They give

    L_A(q) − L_S(q)/2 = d ‖Σᵢ qᵢ‖²/n + L_A(f).

**ALGEBRAIC IDENTITY · Counting convention.** For symmetric A with ordinary strength K and strength K/2 per signed channel, the spin alignment counted once per unordered bond changes from (K/2)L_A to (K/4)L_S. The difference is Kdn‖m‖²/2 plus (K/2)L_A(f). The first term has exactly the form of the earlier mean penalty with coefficient K. The other term can have either sign for general A. This identity does not give equality to a pure penalty or address bond maintenance. If both channels instead use strength K, their alignment is (K/2)L_S.

### A bound with no sign ambiguity

**PROVEN (Lean 4).** For any real r, `mean_split` and `deficit_split` give

    r H(q) − L_S(q)/2 =
        [r H(y) − L_A(y)] + r ‖Σᵢ qᵢ‖²/n + r H(f).

Assume r ≥ 0 and L_A(z) ≤ r H(z) for all zero-sum fields z. Then all three terms on the right are nonnegative. The theorem `mean_bound` gives

    r ‖Σᵢ qᵢ‖²/n ≤ r H(q) − L_S(q)/2.

For unit spins H(q)=n. This inequality measures the room left under an upper bound. It is not a statement about the time derivative of the mean or about attraction to any one configuration. The spectral premise must be supplied separately for the graph and current weights. Neither that premise nor the selection of the signed channels is proved here.

### Replay

Set `FOUNDATION` to a prebuilt checkout of `e8c700f5854039655f18c672d0daee133d08f711`. From the Platonic Manifolds root run

```sh
d=experiments/geometry_of_number/cell_mirror_proof
python3 -B "$d/check.py" --foundation "$FOUNDATION"
python3 -B -O "$d/check.py" --foundation "$FOUNDATION"
```

The [checker](check.py) checks the pinned environment, source hash and axiom dependencies against the [receipt](receipt.json). The only permitted axioms are `propext`, `Classical.choice` and `Quot.sound`.
