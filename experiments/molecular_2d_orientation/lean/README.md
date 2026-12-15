# Which parts of a molecular map can a reference shuffle change?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Isometries between the same molecular and name subspaces preserve the length of every projected query and every distance between projected queries. Normalizing the predictions preserves this independence from orientation. Yet the combined advantage of two correct names can reverse sign. The deciding quantity is the alignment of the molecular difference with the name difference that lies in the target subspace.

## Why the spans stay fixed

**PROVEN (Lean 4)** · Let the rows of X and Y be the selected molecular and name vectors in their respective charts. The cross matrix after relabeling is Xᵀ Π Y. In [Orientation.lean](Orientation.lean), `orientation_range` states that if Y maps onto the coefficient space and Π is invertible, then

    range(Xᵀ Π Y) = range(Xᵀ).

Here the first argument of the theorem is the synthesis map Xᵀ. Applying the same theorem to Yᵀ Πᵀ X gives the corresponding target statement when X maps onto the coefficient space. Both hypotheses hold in exact arithmetic for two matrices of full row rank. They allow any permutation of the selected anchors.

**ALGEBRAIC IDENTITY** · In a compact SVD Xᵀ Π Y = L Σ Rᵀ, the nonzero singular vectors of L span the source space S and those of R span the target space T. With column-vector queries, R Lᵀ projects onto S and carries S isometrically onto T. For the 96-anchor test this requires keeping all 96 directions when both matrices have row rank 96. A numerical rank cutoff that removes a direction can change the effective subspace. The Lean results assume the stated maps and projections. The numerical fit, its rank and the SVD implementation require separate checks.

## What a signed margin measures

**PROVEN (Lean 4)** · Write P and Q for orthogonal projection onto S and T. Let U carry S isometrically onto T. The lemmas `orientation_retained`, `orientation_normalize` and `orientation_unit_geometry` show that U preserves the retained lengths and pair distances. Unit normalization commutes with U, and both distances and inner products among normalized predictions are independent of U. Lean sends a zero vector to zero when normalizing. Only nonzero vectors become unit vectors.

For molecules x and y take p = normalize(Px) and q = normalize(Py). For their candidate name vectors a and b, set d = p − q and e = Q(a − b). The lemmas `orientation_pair_margin` and `orientation_alignment` give

    ⟨Up, a − b⟩ + ⟨Uq, b − a⟩
      = ⟨Ud, e⟩
      = ‖d‖ ‖e‖ ⟨normalize(Ud), normalize(e)⟩.

For nonzero d and e the last inner product is the cosine with the **projected** name difference. If either vanishes, the sum is zero. The same identity holds for raw p and q. A positive sum need not imply two correct individual choices. The [previous pair-margin proof](../../molecular_2d_differences/lean/ROTATION.md) explains the role of unequal query radii.

**PROVEN (Lean 4)** · `orientation_negation` constructs another isometry between the same spans by negating every output. It reverses every signed contrast. This example concerns the freedom available to isometries. It gives no guarantee that a permutation of the anchors produces negation, that shuffled fits average to zero or that correct pairing improves empirical alignment. Any spelling adjustment must hold the candidate vectors fixed across the maps for this interpretation.

## Replay

Run `python3 -B experiments/molecular_2d_orientation/lean/check.py` from the leaf repository. The [checker](check.py) uses a prebuilt Foundation checkout pinned in the [receipt](receipt.json). Supply its path with `--foundation` if needed. The check compares source SHA-256 and transitive axiom dependencies for each theorem.
