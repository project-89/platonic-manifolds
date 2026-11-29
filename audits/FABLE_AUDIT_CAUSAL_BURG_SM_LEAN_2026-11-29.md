# Audit: `CausalBurgShermanMorrison.lean` (Rung 0)

## Executive summary

**`Verdict: FAIL`** — **(0 P0, 7 P1, 6 P2)**

The Lean is sound and every kernel, axiom, hygiene and governance gate passes. The failure is prose fidelity only: several prose sites state a formula without a hypothesis it needs, one index is never bound, and one docstring assertion is uncertified. All seven P1 fixes are prose edits (one optionally a one-line `example`); no proof changes.

No repository file was modified, and `lake build` / `gen_views` were not run. Audited at HEAD `796c3cd51`, source sha256 `3b95922f…`.

## Family-by-family audit

**Family 1 (7 theorems): sound.**
- I re-derived all seven statements by hand; signs, factors and the `T = 0` base case (`det (ε₀ • 1) = ε₀^D`) are correct.
- No junk values: every inverse is of a `PosDef` matrix, and every `log` argument is positive.
- Prose defects: P1-1, P1-2, P1-3, P1-5.

**Family 2 (4 theorems): sound.**
- 2.1: the resolvent split `G R + ε R = 1` and `tangProj z z = 0` on unit `z` give the stated sign.
- 2.2: all five filter properties are correct; the limit holds for every real `lam`.
- 2.4: the chord bound reduces to `(r − 1)²(r + 2) ≥ 0`, and `1 ≤ normSq (z + η • v)` rules out the `1/√0` junk case.
- Prose defects: P1-4, P1-7.

**Family 3 (5 theorems): sound.**
- 3.1–3.4 are correct as stated.
- 3.5: I re-derived the ambient gradient, the `−t` decompositions, the `2 •` factor against `su2Flow`, and the `P = (G + ε • 1)⁻¹` identification.
- A numeric check of 3.5 on 200 random instances (N = 1–4) gave a maximum residual of 7e-15 across all four conjuncts.
- 3.5 is non-vacuous: conjunct 2 is an unconditional existence statement, and a concrete `N = 2` instantiation (including conjunct 4 with `G = 0`, `ε = 1`, `P = 1`) elaborated in memory.
- Prose defect: P1-6.

**Family 4 (3 witnesses): sound.**
- I recomputed every rational: `S₁`, `S₂`, both determinants (3/4, 189/100), both inverses, the factors 3 and 63/25, the scaling 25/63, all `huberFilter` values and ratios, and `10/√101`.
- No numerical mismatch between prose and statements.

## Findings

### P0
None.

### P1

| ID | Lines | Defect | Fix |
|---|---|---|---|
| P1-1 | 24, 490–492, 1361–1362 | Thm 1.4: no prose site (header, docstring, title) states `S.PosDef`. The identity is false without it: for D=1, S=−1, z=1 the left side is −1 and the right side is 0. Kernel-checked. | Prefix "for `S.PosDef`," at all three sites. |
| P1-2 | 25–27, 1368–1370 | Thm 1.5: header bullet and title omit `S.PosDef`. The `0 ≤` bound fails for S=−1, z=0, v=1. Kernel-checked. | Prefix "for `S.PosDef`,". |
| P1-3 | 28–29 | Thm 1.6: header bullet omits `S.PosDef`. The identity fails for singular S (S=0, z=1 gives 1 ≠ 0). Kernel-checked. | Prefix "for `S.PosDef`,". |
| P1-4 | 1406–1408 | Thm 2.3 title claims "identical PosDef causalGramSum" without `0 < ε₀`. False at ε₀ = 0. Kernel-checked. | Insert "for `0 < ε₀`,". |
| P1-5 | 32, 104, 1384 | `S_t` is never bound. The module uses the inclusive sum at index `t` for `causalBurgTangentForce`, and under that reading the telescoping identity is false (gap 4.47 on a random instance). | Add "where `S_t := causalGramSum ε₀ z t` (strictly prior, τ < t)". |
| P1-6 | 1438–1440, 1446–1447, 1453–1456 | Family 3 titles omit needed hypotheses: 3.3 unit `z`; 3.4 leaves `δ` undefined; 3.5 row-`i₀` symmetry of `K` (the `coupledLoheDescentField` decomposition fails without it; numeric residual 0.58). | Add "unit `z`, tangent `v`"; "given `√normSq (z (k+1) − z k) ≤ δ k`"; "row-`i₀`-symmetric `K`" and "`G.PosSemidef`, `0 < ε`". |
| P1-7 | 166–168 | `tangentRetract` docstring says it "coincides definitionally" with `sphereRetract`; no declaration certifies this and it is not marked informal. It is true: `rfl` passed in memory. Lowest materiality. | Add `example … := rfl`, or mark as "not certified here". |

### P2

| ID | Lines | Note | Suggested change |
|---|---|---|---|
| P2-1 | 73–74, 949 | "into `T_{U_{i₀}} SU(2)`" is a gloss; tangency of the image is not a conjunct. It is true (numeric check). | Say "tangency not restated here", or add a conjunct. |
| P2-2 | 958, 960, 980, 986 | 3.5 hypotheses are stronger than used: `P.PosDef` enters only as `Pᵀ = P`; `G.PosSemidef` and `0 < ε` are redundant given `hP` and `P = (G + ε • 1)⁻¹`; `hK` is not needed for the two `su2Flow` conjuncts (residual 1e-15 without it). | Informational; generalise if wanted. |
| P2-3 | 9, 706, 714, 1406 | 2.3: "strict" means non-anticipation on τ ≤ t, not independence of the present input. Conjunct 5 needs only τ < t. No `smUpdate` appears, and the general recursion `S_{t+1}⁻¹ = smUpdate S_t⁻¹ (z t)` is not registered despite the module title. | Add the recursion as a conjunct; drop or define "strict". |
| P2-4 | 80–81, 1121 | 4.1: the header says the witness proves the determinant lemma, but no conjunct states it (it follows arithmetically). "Unit-sphere sequence" has a zero tail. | Reword to "consistent with"; say "first two terms unit". |
| P2-5 | 105–113, 156, 936 | Naming links neither formalized nor disclaimed: `huberFilter` as the spectrum of `G (G + ε I)⁻¹`; "Burg energy" in 3.5 versus the log-det functional; 3.5's `P` is never instantiated at the causal precision. | One HARD BOUNDARY line, or short lemmas. |
| P2-6 | 386, 815, 833 | 1.2 conjunct 2 is implied by conjunct 1; sign-vector hypothesis has two different forms in 3.1 and 3.2. | Cosmetic. |

## Governance, hygiene and axiom verification

| Check | Result |
|---|---|
| `git status` / `git diff` | Only the 2 expected files; `Foundation.lean` +1 import at L415, after `SpectralLoheNystromDuality`, before `FrozenRootFlags`. Unchanged after the audit. |
| `generated/registry.yaml` | Untouched; `node_count: 2256`; no `CausalBurgSM` entries. |
| In-memory re-elaboration of source | Exit 0, **0 errors, 0 warnings**. |
| `#print axioms`, all 19 | Exactly `[propext, Classical.choice, Quot.sound]` for each. |
| `.olean` freshness | Lake trace source hash `220f7ff6b27fb512` equals the hash of the current source; olean hash matches its record; same for `Foundation.olean`. |
| Forbidden tokens | None (`sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, `set_option`, `maxHeartbeats`). |
| Attributes / instances / notation / macros | None. |
| Lemmas | 21, all `private`; no public `lemma`. |
| Line length | Maximum 100 (L1366); none over 100. |
| Theorem ↔ `NodeMeta` | 19 ↔ 19, same order, no duplicates; all `rung := 0`, `kind := .proven`, `imports := []`. |
| Root flags | 18 `.mathematics`, 1 `.rooted` (`causal_burg_quat_flow_eq_loheRHS_add_burg`). |
| `reachesSpine` | True for the `.rooted` node; false for all 18 `.mathematics` nodes. |
| `rootFlagViolations` | 0 over all 2275 rows. |
| `rungLeaks` | 0 for the 19 new nodes and 0 over all 2275 rows. |
| Node count | **2275 = 2256 + 19**. |

## Coverage and limits

- The axiom gate was re-run for the 19 new nodes only; the 2256 existing nodes were covered by the root-flag and rung gates but not by a fresh axiom scan.
- The gate functions came from `Tools/GenViews.lean`: the full-environment run elaborated that file from source, while the source re-elaboration run used a copied excerpt. Neither called `main`.
- Numeric checks of 3.5 are floating-point evidence for my reading of the definitions; the kernel check is the authority on the statements themselves.
- Informal remarks marked "not formalized here" (Gaussian information gain, MQAR diagnostics) were checked for marking only; I verified the Gaussian formula by hand, not the empirical claim.
- Two things outside the audited files:
  - `Tools/GenViews.lean` L26 emits a `String.trim` deprecation warning.
  - The sibling title at `SpectralLoheNystromDuality.lean` L4935 has the same row-symmetry omission as P1-6.
- The machine was under heavy load from other sessions (load average about 150), so I ran one Lean process at a time.

The report and fix list are also saved at `<home>/.claude/plans/you-are-an-adversarial-keen-acorn-of-432c5582-18fd-438f-832b-4c7e4aa90acc.md`.


---

# Round 2 Re-Audit: CausalBurgShermanMorrison.lean

**`Verdict: FAIL`** — `(0 P0, 1 P1, 6 P2)`

All seven Round-1 P1s are resolved, the Lean is sound, and every kernel, axiom, hygiene and governance gate passes. The failure is one new prose defect introduced by the P2-5 fix: HARD BOUNDARY L122–123 asserts a `PosDef` property without `0 < ε₀`. The 6 P2 are 4 new plus 2 Round-1 items left unchanged (P2-2, P2-6).

The verdict hinges on how that one sentence is graded. I graded it P1 because it is the same defect class as Round-1 P1-4 (same hypothesis, same predicate, same counterexample). If you accept "by Theorems 1.7 and 1.3" as importing Theorem 1.7's hypothesis, it drops to P2 and the verdict is PASS.

No repository file was modified, and `lake build` / `gen_views` were not run. Audited at HEAD `796c3cd51`, source sha256 `79bb7069…c5907c` (identical before and after).

## Disposition of Round-1 findings

| ID | Status | Current lines | Evidence |
|---|---|---|---|
| P1-1 | RESOLVED | header L24–25; docstring L507–509; title L1396–1397 | All three sites now say "for `S.PosDef`". |
| P1-2 | RESOLVED | header L26–28; title L1403–1405 | Both say "for `S.PosDef`"; docstring L526 already did. |
| P1-3 | RESOLVED | header L29–30 | "for `S.PosDef`" added; docstring L555 and title L1411 agree. |
| P1-4 | RESOLVED | title L1442–1445 | "for 0 < ε₀ and S_k := causalGramSum ε₀ z₁ k, …". |
| P1-5 | RESOLVED | header L31–35; HARD BOUNDARY L107–110; title L1418–1420 | `S_t := causalGramSum ε₀ z t` (strictly prior, `τ < t`) bound at all three sites. |
| P1-6 | RESOLVED | titles L1475–1477, L1483–1485, L1491–1495 | 3.3 has "unit z and tangent v (z ⬝ᵥ v = 0)"; 3.4 defines the `δ k` bounds; 3.5 has "row-i₀-symmetric K", "G.PosSemidef, 0 < ε". |
| P1-7 | RESOLVED | docstring L178–181; `example` L185–187 | `rfl` elaborates from source and against the compiled olean. |
| P2-1 | RESOLVED | docstring L974; header L78; HARD BOUNDARY L123–125 | Gloss is now "into `M₂(ℂ)`"; tangency is explicitly not claimed; no `T_{` remains. |
| P2-2 | UNCHANGED (informational) | L983 `hP`, L985 `hK`, L1005 | Hypotheses still stronger than used; not a defect. |
| P2-3 | RESOLVED, cosmetic residue | conjunct 6 at L731–732 / L741, proof L765–767; docstring L723, L730; header L46–51 | Recursion registered. "Strict" survives only in section heading L618 and the theorem name. |
| P2-4 | RESOLVED | conjuncts L1169, L1174; proofs L1258–1263; header L82–87; docstring L1146–1147 | Both factorizations are conjuncts, proved via `matrix_determinant_lemma_rankOne`; "unit initial vectors … zero tail". |
| P2-5 | RESOLVED, but introduced R2-P1-1 | HARD BOUNDARY L111–117, L118–123 | Filter/spectrum link and surrogate-vs-log-det are disclaimed. |
| P2-6 | UNCHANGED (cosmetic) | L398 / L403; L840 vs L858 | Header L19–20 now says "hence"; the two sign-vector forms remain, each stated explicitly. |

## Verification of modified and added statements

- **Theorem 2.3 conjunct 6 (L741):** `(causalGramSum ε₀ z₁ (t + 1))⁻¹ = smUpdate (causalGramSum ε₀ z₁ t)⁻¹ (z₁ t)` is correct.
  - It follows from `causalGramSum_succ` and Theorem 1.3 at `S_t`, which is `PosDef` by Theorem 1.7 under the stated `0 < ε₀`.
  - It does not use `z₂` or the prefix hypothesis, so it gives the recursion for every sequence and step, as the docstring says.
  - A numeric check on 300 random instances gave a maximum residual of 2e-14, and an in-memory instantiation against the compiled olean kernel-checked.
- **Theorem 4.1 new conjuncts (L1169, L1174):** `det S₁ = det S₀ * 3` and `det S₂ = det S₁ * (63/25)` are correct. I recomputed every Family 4 number with exact rationals and found no discrepancy between prose and statements.
- **`example` (L185–187):** certifies `tangentRetract z (tangProj z g) η = sphereRetract z g η` by `rfl` and adds no constant.
- **Prose:** I read all 129 header lines, 7 definition docstrings, 19 theorem docstrings and 19 titles against the Lean statements. Apart from the findings below, every hypothesis is stated and every symbol is bound.
- **New HARD BOUNDARY text:**
  - Indexing (L98–101) matches the definition at L163–166.
  - The Gaussian remark (L107–110) is correct and marked informal.
  - The surrogate and tangency disclaimers (L118–125) are accurate except for the one clause in R2-P1-1.

## New findings

### P0
None.

### P1

| ID | Lines | Defect | Fix |
|---|---|---|---|
| R2-P1-1 | 122–123 | "though any `causalGramSum` inverse satisfies `P.PosDef` by Theorems 1.7 and 1.3" omits `0 < ε₀`. Kernel-checked false at `ε₀ = 0` and at `ε₀ = -1` (`D = 4`, `t = 0`). With `0 < ε₀` it is true and follows from exactly those two theorems (kernel-checked). Lowest materiality. | "though for `0 < ε₀` and `D = 4` any such inverse satisfies `P.PosDef` …"; a rewrapped L122–125 is in the plan file. |

Round 1 also counted a header-only site whose bullet named its theorem (P1-3) and a HARD BOUNDARY site (P1-5), so the citation does not cure the omission under that rubric.

### P2

| ID | Lines | Note | Suggested change |
|---|---|---|---|
| R2-P2-1 | 1434–1436 (title 2.2; not on the Round-1 fix list) | "satisfies ε h(lam) ≤ lam" takes its `lam ≥ 0` scope only from the preceding "[0, ∞)" clause. Read over all reals it is false (ε = 1, lam = −2; kernel-checked). Header L44 and docstring L668 state the range. | "ε h(lam) ≤ lam on [0, ∞)". |
| R2-P2-2 | 618 | Section heading still says "Strict Causality"; the rest of the prose now says "non-anticipating". | Align the heading. |
| R2-P2-3 | 123; 84–85; 1512–1513 | Unbound shorthand: `U_{i₀}` (inside a disclaimer), `P₁` / `P₂` in the 4.1 header bullet, "ratio" in title 4.2. None carries a formula that another reading would falsify. | Bind each once. |
| R2-P2-4 | 114–116 | The informal eigenmode remark leaves "`G + ε I` invertible" implicit. It is marked informal and true under that condition (numeric residual 2e-15). | Add "for `G.PosSemidef`, `0 < ε`". |

## Governance, hygiene and axiom verification

| Check | Result |
|---|---|
| `git status` / `git diff` | Only ` M Foundation.lean` (+1 / −0) and the untracked module. Unchanged after the audit. |
| `Foundation.lean` | Import at L415, after `SpectralLoheNystromDuality` (L414), before `FrozenRootFlags` (L416, last line). |
| `generated/registry.yaml` | Untouched; `node_count: 2256`; no `CausalBurgSM` entries. Byte-identical to the in-memory render of the 2256 pre-existing rows. |
| In-memory re-elaboration of source | Exit 0, **0 errors, 0 warnings**. |
| `#print axioms`, all 19 | Exactly `[propext, Classical.choice, Quot.sound]` for each. |
| Public theorems ↔ `NodeMeta` | 19 ↔ 19, same order, no duplicates, `node_<decl>` naming. |
| `example` | Adds 0 constants. The module has 106 constants both from stdin and in the compiled olean, none named `_example`: 19 public theorems, 26 public defs (7 + 19 nodes), 21 private lemmas, 40 auto-generated auxiliaries. |
| `.olean` freshness | Lake hash of the current source `1e7c0381fe372c85` equals the trace input; olean hash `035b1d8c33f6c526` equals its record; same for `Foundation.olean`. Compiled titles equal source titles, 19 of 19. |
| Forbidden tokens | 0 (`sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, `set_option`, `maxHeartbeats`). |
| Attributes / instances / notation / macros | None. |
| Lines > 100 chars | 0; maximum is 100 (six lines). |
| Public `lemma` | 0; all 21 lemmas are `private`. |
| Node count | **2275 = 2256 + 19**. |
| Node fields | All 19: `rung := 0`, `kind := .proven`, `imports := []`. |
| Root flags | 1 `.rooted` (`causal_burg_quat_flow_eq_loheRHS_add_burg`) + 18 `.mathematics`; none in `frozenRootFlags`. |
| Axiom gate | 0 violations over all 2275 rows (0 sorry, 0 off-allowlist). |
| Rung leaks | 0 over all 2275 rows. |
| Root-flag violations | 0 over all 2275 rows. |
| `reachesSpine` | True for the `.rooted` node; false for all 18 `.mathematics` nodes. |


## Coverage and limits

- No copy of the Round-1 source (sha `3b95922f…`) exists, so I could not diff. I audited the whole current file and located the fixes from Round-1 line references.
- Theorem 3.5 was not re-run numerically this round. Its statement is kernel-checked, and I re-derived the four conjuncts by hand against the upstream definitions.
- The gate functions came from `Tools/GenViews.lean` elaborated from source with a driver; `main` was not called and nothing was written. Unlike Round 1, the axiom scan covered all 2275 rows.
- Informal remarks were checked for marking and for correctness of the formula, not for the empirical claims.
- Outside the audited files: `Tools/GenViews.lean` L26 still emits a `String.trim` deprecation warning, and I did not re-check the sibling title Round 1 flagged in `SpectralLoheNystromDuality.lean`.
- One scratch file was created under `/tmp` for the hash computation and deleted; nothing in the repository was touched.
- The machine was at load 150–190 from other sessions, so I ran one Lean process at a time.
- R2-P1-1 is a header-comment edit, but it changes the source hash, so the olean must be rebuilt and the three in-memory checks re-run.

The report and the rewrapped fix are also saved at `<home>/.claude/plans/you-are-an-adversarial-fizzy-pie-of-cf07911e-717d-418f-9f5a-1704e6f78640.md`.


---

# Round 3 Re-Audit: CausalBurgShermanMorrison.lean

**`Verdict: PASS`** — (0 P0, 0 P1)

All five Round-2 findings are resolved, the Lean is sound, and every kernel, axiom, hygiene and governance gate passes. I found no new P0 or P1 anywhere in the file. Two new cosmetic P2 notes are listed below, and two Round-1 P2 items remain unchanged; none affects the verdict.

No repository file was modified, and `lake build` / `lake exe gen_views` were not run. Audited at HEAD `796c3cd51` on `feat/causal-burg-sherman-morrison-lean`, source sha256 `6031cd0c…f139` (identical before and after).

## Disposition of Round-2 findings

| ID | Status | Current lines | Evidence |
|---|---|---|---|
| R2-P1-1 | RESOLVED | L122–124 | Now reads "though for `0 < ε₀` and `D = 4`, any inverse `(causalGramSum ε₀ z t)⁻¹` satisfies `PosDef` by Theorem 1.7 and `Matrix.PosDef.inv`". Kernel-checked from exactly those two ingredients, and that inverse is accepted as `P` by Theorem 3.5. The `ε₀ = 0` counterexample (`D = 4`, `t = 0`) still kernel-checks, so the added hypothesis is the one that was missing. |
| R2-P2-1 | RESOLVED | title 2.2, L1436–1438 | "`ε * h(ε, lam) ≤ lam` on [0, ∞)", with `h(ε, lam) := lam / (lam + ε)` bound in the title. The limit clause says "for all lam : ℝ", matching conjunct 5. |
| R2-P2-2 | RESOLVED | L620 | Heading now says "Causal Prefix Invariance". "strict" survives only in the declaration name `causal_shermanMorrison_strict_causality` and in ordinary usage ("strictly prior", "strictly increasing"). |
| R2-P2-3 | RESOLVED, cosmetic residue | L84–85; L124–126; L1513–1515 | `S_k := causalGramSum ε₀ z k` is bound and `S₁⁻¹`, `S₂⁻¹` replace `P₁`, `P₂`. `U_{i₀}` is replaced by `SpineSU2.ofQuat q hq 1 i₀`, which elaborates. Title 4.2 writes both ratios out. Residue is in R3-P2-1 and R3-P2-2. |
| R2-P2-4 | RESOLVED | L114–116 | "for `G.PosSemidef` and `0 < ε`" added; still marked informal. I re-derived the identity by hand. |

## New findings

### P0
None.

### P1
None.

### P2

| ID | Lines | Note | Suggested change |
|---|---|---|---|
| R3-P2-1 | L75; L123–126 | In the Theorem 3.5 HARD BOUNDARY bullet, `t` is the time index in `(causalGramSum ε₀ z t)⁻¹` and, one sentence later, the constrained gradient in `toMatrixℂ (2 • (-t))`. Header L75 also uses `-t` without introducing it. `SpineSU2.ofQuat q hq 1 i₀` is an `SU2Oscillator`; the `SU(2)` point is its `.U` (equal to `toMatrixℂ (q i₀)` by `rfl`). The sentence is a disclaimer and asserts no formula. | "for the constrained gradient `t` of Theorem 3.5" and "at `(SpineSU2.ofQuat q hq 1 i₀).U`". |
| R3-P2-2 | L89–90; L1274–1277 | One-argument `h(lam)` is used without a binding in the 4.2 header bullet and docstring; only the titles bind `h`. Context fixes the meaning and every value is correct. | Add "with `h(lam) := huberFilter ε lam`". |

Unchanged from Round 1, informational only:
- **P2-2** (L985, L987, L1007): Theorem 3.5 hypotheses are stronger than used.
- **P2-6** (L404–405; L842 vs L860): 1.2 conjunct 2 follows from conjunct 1; two forms of the sign-vector hypothesis.

## Governance, hygiene and axiom verification

| Check | Result |
|---|---|
| `git status` / `git diff` | Only ` M Foundation.lean` (+1 / −0) and the untracked module. Unchanged after the audit. |
| Source sha256 | `6031cd0c87d80c945d699350764eb8247ae634b7d0e5f030fcea7ca5cf19f139`, as stated; 1,528 lines. |
| `Foundation.lean` | Import at L415, after `SpectralLoheNystromDuality` (L414), before `FrozenRootFlags` (L416, last line). No duplicate imports. |
| `generated/registry.yaml` | Identical to HEAD; `node_count: 2256`; no `CausalBurgSM` entries. Byte-identical to the in-memory render of the 2256 pre-existing rows. |
| In-memory re-elaboration of source | Exit 0, **0 errors, 0 warnings**, with the build's `autoImplicit=false` options. |
| `#print axioms`, all 19 | Exactly `[propext, Classical.choice, Quot.sound]` for each; `collectAxioms` agrees from source and from the compiled olean. |
| `.olean` freshness | Lake hash of the current source `22ff58429f866d32` equals the trace input; olean hash `61bd723bf90e340a` equals its record. Same for `Foundation.lean` (`27c7f339c391a39f`) and `Foundation.olean` (`086478e319a4ea6d`). |
| Compiled vs source | Titles equal 19 of 19; statement hashes equal 19 of 19; 106 constants in both with the same names and kinds; none named `_example`. |
| Forbidden tokens | 0 (`sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, `set_option`, `maxHeartbeats`, `opaque`, `decide`). |
| Attributes / instances / notation / macros | None. |
| Lines > 100 chars | 0; maximum is 100 (seven lines). |
| Public `lemma` | 0; all 21 lemmas are `private`. |
| Public theorems ↔ `NodeMeta` | 19 ↔ 19, same order, no duplicates, `node_<decl>` naming. |
| Node fields | All 19: `rung := 0`, `kind := .proven`, `imports := []`. |
| Node count | **2275 = 2256 + 19**, all distinct. |
| Root flags | 1 `.rooted` (`causal_burg_quat_flow_eq_loheRHS_add_burg`) + 18 `.mathematics`; none in `frozenRootFlags`. |
| Axiom gate | 0 violations over all 2275 rows (0 sorry, 0 off-allowlist). |
| Rung leaks | 0 over all 2275 rows. |
| Root-flag violations | 0 over all 2275 rows. |
| `reachesSpine` | True for the `.rooted` node (its statement uses `Coupling`, `loheRHS` and `SpineSU2.su2Flow` directly); false for all 18 `.mathematics` nodes. |

## Coverage and limits

- No copy of the Round-2 source (sha `79bb7069…`) exists, so I could not diff. I re-read the whole file and checked every header bullet, docstring and title against its Lean statement. I cannot say whether R3-P2-1 and R3-P2-2 are new text or text earlier rounds passed over.
- I recomputed every Family 4 number by hand and re-derived the Theorem 3.5 conjuncts by hand. I ran no floating-point checks this round.
- The gate functions came from `Tools/GenViews.lean`, elaborated from source with a driver. `main` was not called and nothing was written.
- Outside the audited files: `Tools/GenViews.lean` L26 still emits a `String.trim` deprecation warning.
- Informal remarks were checked for marking and for the formula, not for the empirical claims.
- One of my scratch counterexamples failed on a tactic step on the first attempt; the corrected version passed. It was not an issue in the module.
- I created no scratch files. The harness wrote one task-output log under `/private/tmp`.
- I ran one Lean process at a time; machine load was about 145 at the start.
- The registry still has 2256 rows; regenerating views is the remaining integration step and was out of scope here.

The session was in plan mode with no exit-plan tool available, so the report is also saved at `<home>/.claude/plans/you-are-an-adversarial-crystalline-willow-of-d9eb7b7b-7312-426f-b831-0600a0af695f.md`; it has not been appended to the Round 1/2 transcript file.
