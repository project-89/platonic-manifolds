# When do we hear the answer to the inverse question?

## Story Emerging from the Data

We saw some wrong answers that made sense when we turned the question around. Now we will predict every answer, including where the reader should be unable to choose. We can also construct two tables where the correct answers change places. If the entire response remains the same, a reader who only gets that response has a real information problem. We will check what additional measurement can resolve it.

## Technical Details & Receipts

**HYPOTHESIS · R-U3.** The weights left by a single write give two different answers equal support. A third role can break that tie. This study predicts which answer wins before simulating new tables, including a nonbinary construction. The table is supplied. No inference about the distribution of mathematical operations, learned arithmetic, the integers, or zeta zeros. See the parallel [capacity](../capacity/PROTOCOL.md) and [orientation](../dimensions/PROTOCOL.md) protocols for separate questions.

### Prospective rule

**ALGEBRAIC IDENTITY · Conditional.** Use full, commutative Latin tables with neutral 0 and every square 0. Write a, probe b, with a,b distinct and nonneutral. Let F=a⋆b, L solve a⋆L=b, and R solve b⋆R=a. These are all outside {0,a,b}. Every translation is bijective. The issue is whether a translation undoes itself.

In ordinary rows (two distinct nonneutral operands), assume strengths kᵢ if a is an operand, kₒ if it is the output and k₀ otherwise. Let kₛ denote strengths of nonneutral squares other than a's. Write d=k₀−kᵢ, u=k₀−kₒ. For j outside {0,a,b}, the zero-phase derivative of velocity at j with respect to b is

    D(b,j) = 2 [k₀ − d (1[j=F] + 1[j=L]) + u 1[j=R]].

Both orientations contribute. The two positive terms in the expanded response come from rows sending b to j or j to b. A row with b,j as its two inputs contributes negatively. For j=a this gives 2(kₒ+kᵢ−kᵢ)=2kₒ. For j=0 the b-square supplies 2kₛ and unit rows cancel. The partial [Lean bridge](lean/README.md) covers the distinct-site formula under its stated premises. The numerical inequalities and the reduction of a live evolution to these weights need their own checks.

**HYPOTHESIS.** Suppose kᵢ < min(kₒ,kₛ), u>0. For F=L that answer wins even if R=F. For F≠L, R=L favors F, R=F favors L, and a third distinct R leaves a tie. Replacing only ordinary output-a weights by k₀ should make every F≠L question tie and retain every F=L answer. This edit requires the grader's table and a, so it is a causal intervention only. The actual reader is unchanged.

### Tables and locked forecasts

**HYPOTHESIS.** The grader permutes standard labels using one seed per size. All queries use distinct ordered nonneutral operands. These are exhaustive finite checks on related cases. No statistical independence, fitted parameters, or held-out edges. Prior [R-U2](../universes/PROTOCOL.md) tables alone were used for dynamics in development. Construction and forecast counts on the new rules were checked before lock.

- Left and right use n=16, seed 96716. In symbols (p,s) with s the two low bits, combine as (p XOR q, s XOR t XOR μ[p,q]). μ is symmetric, with zero diagonal and row 0. On high pairs 12,13,23 use offsets (0,1,2) for left and (1,0,2) for right. These twins exchange F and L for high-part 1 writers against high-part 2 or 3 probes. Same labels for both worlds. They are a paired intervention, with no claim of nonisomorphism.
- Circle uses n=22, seed 96722. The 21 nonneutral symbols are residues mod 21. Distinct ones multiply to their midpoint using the modular inverse of 2. Each squares to the neutral outside these residues. Each row covers its own label in the unit column and every other residue by the midpoint map.
- Mixed uses n=32, seed 96732 and the same low-bit construction. For lexicographic triples {i,j,i XOR j} of distinct nonzero high parts, assign offsets on their lexicographic pairs in order 000,111,011,101,110,123,201. Each high pair occurs once. The output high part determines the other input high part given the first, then the low part follows uniquely.

| Rule · HYPOTHESIS | Both F=L | F only selected | L only selected | Tie |
|---|---:|---:|---:|---:|
| Left and right, each | 114 | 0 | 0 | 96 |
| Circle | 42 | 0 | 0 | 378 |
| Mixed | 546 | 96 | 96 | 192 |

### Dynamics and decisions

**HYPOTHESIS.** Reuse [R-U2's flow, capital, numerical controls, write and delayed read](../universes/PROTOCOL.md) without tuning. Dimensionless Bθ product residuals drive θ̇=−Bᵀ(K sin(Bθ)), K̇=η[(I₁/I₀)(K) cos(Bθ)−K/4]. Unit live start with η=1, fixed unit and double controls η=0. Free capital Σ[K cos(Bθ)−U(K)], U(1)=0, U′=K/(4 I₁/I₀). Every write, reset, intervention and read is external work, recoverable by differencing this function from saved states. Write +.9 radians, wait 16/n at double base RK4 frequency and reset phases on a clone. The reader sees only b and slopes from ±.02, ±.01 Richardson pulses. Pick the minimum except b. Gaps ≤10⁻⁷ tie and count as product misses. The table-based forecast is evaluated separately from actual product success. A register holding a and the table can solve every query.

- Require positive strengths, finite arrays, no autonomous capital drop over checkpoints >10⁻⁹, transplant and restoration error <10⁻¹⁰ and derivative agreement with the weighted Gram matrix <10⁻⁶. Instrument failure stops interpretation. Within-role spread <10⁻¹⁰, both strict strength advantages >10⁻⁶ and full off-probe prediction error <10⁻⁶ are separate mechanism checks.
- Primary test requires **every** reset choice and abstention to agree with the frozen forecast on each table. Require natural-phase choices separately with peak residual phase <10⁻⁸. Fixed, double, mean and residual-only controls must tie on every query. Report the same shared shuffle within each table using seed [table seed,9]. Require the exact edited prediction separately. Positive instrument control requires perfect simultaneous inference using the earlier unit-strength .8-radian mixed velocity, with both sites given. This is a different information budget.
- For the twins, require 32 changed products in the designated block and max discrepancy <10⁻¹⁰ in all measured reset slopes for those four writers (including diagonal and unit), phases and strengths at all checkpoints. Report finite numerical agreement separately from the conditional algebra. A near tie alone cannot prove impossibility for a reader with unlimited precision.
- Use the [shared driver](run.py) for all three panels on a clean Git archive, with independent optimized replays. One NPZ per panel, finite numeric arrays, JSON scores recomputed on reload, SHA-256 manifests, elapsed seconds and native peak RSS. Keep every result. Treat all numerical outcomes as PRELIMINARY / EXPLORATORY.
