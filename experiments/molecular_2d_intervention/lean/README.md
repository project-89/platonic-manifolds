# What a same-class donor swap can establish

## Story Emerging from the Data

**PROVEN (Lean 4)** · If both donors produce the same patch and the
recipient scores deterministically, the two assignments tie. A generic
preference for one answer also cancels when it contributes the same
additive score to both rows. A positive contrast means switching the
donor shifted the relative preference toward the matched answer. The
recipient can still prefer the same answer under both patches.

## Score and assumptions

**PROVEN (Lean 4)** · [Intervention.lean](Intervention.lean) takes a
real score table $S(d,x)$ for one frozen recipient, prompt and scoring
rule. For example, use mean teacher-forced token log likelihood of
answer $x$ after patching donor $d$. Hold both answer strings fixed.
If answers $a,b$ correspond to donors $i,j$, the contrast is

$$
\Delta=(S(i,a)-S(i,b))-(S(j,a)-S(j,b)).
$$

| Theorem | Meaning |
| --- | --- |
| `donorContrast_assignment` | The contrast equals the matched assignment total minus the swapped total. |
| `donorContrast_swap` | Interchanging just the donors negates the contrast. |
| `donorContrast_offsets` | Adding $r(d)+c(x)$ to each final score leaves the contrast unchanged. |
| `donorContrast_shared` | If the donor enters the scorer only through the patch, equal patches imply zero contrast. A shared class centroid is one example. |
| `donorContrast_separable` | All contrasts against one reference row and column vanish exactly when the entire table is additive in donor and answer. |
| `donorContrast_error` | An absolute error of at most $\varepsilon$ on each score bounds contrast error by $4\varepsilon$. |
| `donorCredit_tie` | Zero contrast receives half credit for any nonnegative tolerance. |
| `donorCredit_swap` | With the same four scores, credits for the two donor orders sum to one, including the closed tie band. |

Credit is one above the band and zero below. The final result specializes
the [earlier uniform swap principle](../../molecular_2d_zeronn/lean/Shuffle.lean)
to the fixed four-score comparison. Averaging the two orders gives
half credit by construction. Statistical evidence requires an appropriate
null and sampling unit. Reversing an observed assignment does not create
an independent trial.

**ALGEBRAIC IDENTITY** · If the answer gaps under the two patches are
$+2$ and $+1$, then $\Delta=+1$ although both favor $a$. A score term
that depends jointly on donor and candidate can also survive differencing.
This includes some lexical or length effects. Sequence normalization,
patch implementation, numerical errors and the origin of measured shifts
remain empirical questions. None of these identities establishes
molecular knowledge or correct free generation.

## Recheck

From the Platonic Manifolds root run
`python3 -B experiments/molecular_2d_intervention/lean/check.py`.
The [checker](check.py) uses the pinned Foundation checkout and Mathlib
environment in the [receipt](receipt.json). Pass `--foundation` to supply
another prebuilt checkout at that revision. Each proof is checked against
the source digest and transitive axiom allowlist (`propext`,
`Classical.choice`, `Quot.sound`).
