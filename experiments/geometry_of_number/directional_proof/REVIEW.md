# Independent source review before the experiment

The reader must be able to see the site carrying the answer. All the chosen sites meet that requirement. We also added the missing refinement test on solitary histories before the lock.

## Technical Details & Receipts

**PROVEN (Lean 4) · Scope of the local result.** The separate [receipt](receipt.json) checks the six statements. The following is the independent mathematical review of the working sources, preserved verbatim. The [experiment review](../directional/REVIEW.md) covers the fix.

> The proof answers how much measurement error a stored turn can survive. Its logic fits the chosen probes. The table fixes where a reply can appear, so the experiment tests whether the stored strengths give that reply the right direction and enough strength. Before claiming a pass, check that finer time steps also preserve the answers for turns written alone.
>
> ## Technical Details & Receipts
>
> **R-U6 source review · Conditional pass.** No mathematical blocker found in the proposed Lean statements. I reviewed source only and did not execute Lean or the experiment. The directional receipt was absent at review time.
>
> - `directional_proof/Directional.lean` lines 17–63 prove sharp strict bounds for arbitrary simultaneous componentwise errors in normalized readings. The supplied-site threshold is `m > f + e`. The blind threshold is `m > r + f + 2e` with an attained rival maximum. These match `dimensions/study.py` lines 173–184 and `directional/score.py` lines 11–23 for the specified positive floor.
> - `Directional.lean` lines 98–150 extend `orientation_proof/Orientation.lean` lines 94–104 with silence outside the product. The relabeled XOR table satisfies commutativity and cancellation. All selected triples have distinct sites and eligible rivals. For general use, state explicitly that the target must be outside both cues for the operational interpretation. `triangle_blind` does not require that premise in its abstract predicate.
> - `Directional.lean` lines 68–93 assume exact oddness under simultaneous reversal. For either cue, place its sign first when applying `separation`. This identity cannot establish independent writes, numerical symmetry, or successful formation of a memory.
> - **Fix before lock.** `directional/PROTOCOL.md` lines 17 and 23 require stability of decisions and the primary guarantee, including solitary histories. `directional/study.py` lines 116–128 and `directional/score.py` lines 129–137 only check combined reads under refinement. Use the existing fine solitary strengths to check the same decisions and margins.
>
> Reviewed working sources against leaf base `d4348d134ae63915167d8e21e5539a527a922127`. The prior orientation receipt lists SHA-256 `a1d5c3e530d8aa4ea2c5eb723562bbb65dc877d1628a5e9d8f7a99f55e5257be`.
