# M2D-I3 · What does matching a drug name control?

## Story Emerging from the Data

**PROVEN (Lean 4)** · When two donors have identical measured name
features, a scorer using only those features cannot favor either pairing.
This statement applies to the features actually matched. Two different
names can have equal token counts yet give different spellings to a
scorer. Even one unmatched feature allows a lookup that favors one
pairing, although the actual model may never use it.

## Exact controls

**PROVEN (Lean 4)** · [Matching.lean](Matching.lean) uses the
[same donor contrast as I1](../../molecular_2d_intervention/lean/README.md).
With donors $i,j$ and fixed answers $a,b$, write
$G(S)=(S(i,a)-S(i,b))-(S(j,a)-S(j,b))$.

Let $c$ encode the chosen features, such as a tuple of token lengths
and stem indicators. Suppose a score has the additive form
$T(d,x)=S(d,x)+r(d)+N(c(d),x)$. The term $N$ can depend jointly on the
donor code and the answer. Define $e_x=N(c(i),x)-N(c(j),x)$.

- `nameGap_interaction` gives $G(T)-G(S)=e_a-e_b$.
- `nameGap_exact` gives $G(T)=G(S)$ when the two codes agree.
- `nameGap_all_tie_iff` proves that for distinct answers all code-only
  tables tie if and only if the two codes agree.

## Approximate controls

**PROVEN (Lean 4)** · If $|e_a|\le u$ and $|e_b|\le v$, then
`nameGap_budget` gives $|G(T)-G(S)|\le u+v$. By `nameGap_survives`,
$G(T)>t+u+v$ implies $G(S)>t$ for a chosen tie threshold $t$.
This requires bounds on *scores*. A small edit distance, high fragment
overlap or an approximate length match alone supplies no such bounds.
The lemmas establish neither a decomposition of actual model scores nor
a chemical interpretation of the remaining contrast.

## Verification

From the Platonic Manifolds root, run
`python3 -B experiments/molecular_2d_names/lean/check.py`. The
[checker](check.py) verifies the source digest and transitive axiom
dependencies against [the receipt](receipt.json). Use `--foundation`
to point to another prebuilt checkout at the pinned revision.
