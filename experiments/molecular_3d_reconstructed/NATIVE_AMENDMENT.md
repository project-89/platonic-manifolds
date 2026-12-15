# M3D-03 · Amendment 1 before scoring

**HYPOTHESIS · 15 December 2026.** The [original preregistration](NATIVE_PROTOCOL.md)
at 8810ecc34df98fe0fa52bf88beae5ce6eadc5a20 remains intact. No real
outcome or pilot computation preceded this correction. Synthetic tests
and the [first source review](NATIVE_REVIEW_R1.md) exposed an invariant
control. The initial synthetic test also caught an incorrect slicing of
the tenth similarity threshold, repaired before locking.

**PROVEN (Lean 4).** [TraceSwap.lean](lean/TraceSwap.lean) proves that
exchanging both memory entries at both ends preserves the minimum over
the two possible channel matchings, for arbitrary static costs and a
common standardized scale. A query-only exchange can change that minimum.
A global exchange could at most test floating-point or solver stability.

**Change only the swap intervention.** Keep the original training rows,
pooled scales, seed and solved anchors of the live arm. Recompute that
same reference bath deterministically and check anchor equality.
Exchange the two K entries on held-out rows only. Keep their corresponding
static fields fixed. Verify exact restoration of input by the inverse
exchange, global invariance and a nontrivial query-only effect on a
synthetic fixture. Apply the same rule to the direct and fixed readouts.
This tests dependence on the assignment of memory to channels in the
observed query. It can create an unfamiliar input. A loss on its own
would not establish an advantage over ordinary history. All thresholds,
families, controls, eligibility rules and primary comparisons stand.
