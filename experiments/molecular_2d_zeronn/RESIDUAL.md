# What remains after accounting for shared tokens?

**PRELIMINARY / EXPLORATORY** · Post hoc after M2D-L2. Freeze the
following diagnostic for the partial 9.2B 1,024D atlas, both tasks,
and all five matched 1,024D random token controls. Use the existing
molecular queries. No new retrieval claims or tests of significance.

In each held-out fold, form unit, hollow U-centered Gram matrices
A for the 2D queries and B for text. Replace each token vector with
its own orthonormal basis vector, keeping token IDs, corpus frequencies
and phrase pooling fixed. The resulting Gram matrix L measures the
overlap of the resulting weighted **token counts** exactly, without
any accidental similarity between different tokens.

1. Let C replace each ordered class block of off-diagonal entries by
   its mean and keep the diagonal zero. Subtract C from each matrix,
   giving a, b and l. This removes class-pair means, including any
   fine-grained correspondence absorbed by small blocks.
2. Project a and b separately onto the line spanned by l. Report
   the class term ⟨CA, CB⟩, the shared-token term
   ⟨a,l⟩⟨b,l⟩ / ⟨l,l⟩ and the inner product of the two residuals.
   Their sum must match the original CKA. Keep the original scale.
3. Check both the original CKA and the class term against every
   archived live row. Average over folds, draws and control seeds.
   Use the residual with random dictionaries as a reference for
   chance token correlations and the effects of finite width.

This projects out **one** measure of word-piece overlap. Sequences,
other spelling similarities, rare stems, naming conventions, graph
families within a fold and recurring concepts may remain. A residual
alone cannot establish semantic transfer. Class labels and all test
items enter this descriptive diagnostic, never a prediction rule.
