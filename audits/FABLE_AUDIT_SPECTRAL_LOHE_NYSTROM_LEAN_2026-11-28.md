# Audit report: `SpectralLoheNystromDuality.lean` (Rung 0) + `Foundation.lean` import

## Executive summary and verdict

**Verdict: FAIL** (0 P0, 4 P1, 12 P2).

- **The Lean is sound.** All 37 public theorems re-elaborate from source with 0 errors and 0 warnings, and each depends only on `propext`, `Classical.choice`, `Quot.sound`.
- **No vacuity or constant errors in any statement.** Every factor and sign I recomputed by hand matches the Lean statement.
- **All four P1s are prose.** Docstrings, titles or the module header claim more than, or something different from, the formal statements. Two of them are refuted by machine-checked counterexamples (run in memory, nothing written).
- **Governance is clean.** Registration is 1-to-1, root flags pass the gate, and the diff touches only the two expected files.

Coverage: I read every definition, statement, docstring and NodeMeta record. I read the proof bodies of Families 1, 4 and 5 and of Theorems 2.1–2.6; for the long proofs (2.7–2.9, Family 3 internals) I rely on the kernel check.

Severity used: **P0** = statement false, vacuous, off-allowlist, or a gate fails. **P1** = statement fine, but a docstring/title/header asserts content the statement does not establish. **P2** = wording, naming, conventions, one-step-derivable remarks.

## Family-by-family audit

### Family 1 — Gram/covariance duality, square completion, spine bridges (10 nodes)

No P0 or P1.

- **1.1–1.4:** correct. `participationRatio` is `tr²/frobSq` with junk `0/0 = 0`, but 1.3 holds as an identity even then and 1.4 proves both denominators positive. The three iff characterisations (PR = 1, D, N) are right.
- **1.5–1.6 (square completion):** expanding `(γ/4N)‖G − (N/γ)K‖²` gives exactly `E + (N/4γ)‖K‖²`.
- **1.7 (Dirichlet + InfoNCE):** on the unit sphere `−½⟨K,G⟩ = ½(E_Dir − D(K))` with no symmetry needed. `(γ/4N)·N²‖C‖² = (γN/4)‖C‖²`, and `(γN/2β²)·(β²/2)‖C‖²` matches. `P₂` is correctly disclosed as the quadratic moment, not log-sum-exp.
- **1.8 (sitewise derivative):** `−Σ_j K_{i₀j} z_j` needs the row-symmetry hypothesis, which is present. The four cross terms times `γ/4N` give `γ C z_{i₀}`.
- **1.9 (`su2Energy` bridge):** `su2Energy = −2·H_Lohe` at unit amplitude, so `/4` is right.
- **1.10 (`su2Flow` bridge):** the gradient, both decompositions, and the `2 •` are right, since `U_j − U_k U_jᴴ U_k = 2·tangentProj`. Uphill/downhill signs are consistent with `coupledLoheGradField` and `loheRHS = −tangentProj`. The `∀ t, IsConstrainedGradientFor …` clause is not vacuous: the proof constructs the witness via `isConstrainedGradient_sphere`.

### Family 2 — water-filling, Nyström at t = 1/2, Fiedler transition (9 nodes)

One P1 (F-3).

- **2.1:** fine.
- **2.2 (gap identity):** recomputed. `λ_m = τ + (γ/N)σ_m − max(τ−λ_m, 0)`, complementarity and trace cancellation leave exactly the stated two terms.
- **2.3, 2.4, 2.6:** correct.
- **2.5:** the statement is correct, but the docstring lists a third conclusion that is not in it (F-3).
- **2.7:** correct, including self-loops (`K = dI − L` still holds because `d` includes `w_ii`). Connectivity and simple-Fiedler are independent hypotheses, and K₂ instantiates all of them.
- **2.8:** both regimes correct. For `0 < γ ≤ μ_F` only the top mode clears `τ = d − γ`, giving `G* = 1⊗1`.
- **2.9:** correct as stated; see P2 notes on wording.
- **Spectrahedron vs elliptope:** disclosed accurately in HARD BOUNDARY.

### Family 3 — Schatten-p, entropic, Burg (8 nodes)

Two P1s (F-1, F-2).

- **3.1–3.3 (Schatten):** the stationarity, Bregman gap and `p = 1 + 1/(2t)` algebra are right. Calling it a "cure" is not (F-1).
- **3.4–3.5 (entropic):** KL gap identity recomputed. `0·log 0 = 0` matches the usual convention, so the `σ ≥ 0` domain is honest.
- **3.6–3.7 (Burg):** gap identity and `(τI − K)G_res = αI` are right. Optimality is claimed only over `σ > 0`, so Lean's `log 0 = 0` is never exploited.
- **3.8 (Jacobi):** `C(ε) = C + εA + ε²B` gives `(2/N)·det C·⟨C⁻¹z, δ⟩`, then `−α/N` and `−α` for the two barriers. All three constants are correct for the functions written. The mismatch is with 3.7 (F-2).
- **Spectral simplex vs non-commuting matrices:** disclosed accurately.

### Family 4 — Jordan–Wielandt, product sphere (6 nodes)

One P1 (F-4).

- **4.1–4.5:** correct, including the factor 2 in 4.4 and the `½` averaging in 4.5.
- **4.6:** the Frobenius identities and the equality iff are correct. The docstring's participation-ratio claim is not in the statement and is false at the stated generality (F-4).

### Family 5 — witnesses (4 nodes)

No P1.

- **K₂ values:** `γ_crit = 2`, `G*(γ=1) = 1⊗1`, `G*(γ=4) = !![1, ½; ½, 1]`, `PR = 8/5` and `τ(α) = (α + √(α²+4))/2` all check.
- **Directed shift:** values check.
- One docstring numeric aside is wrong (F-5).

## Findings

### P0 — Critical / blocker

None.

### P1 — Substantive scope / statement / title

| ID | Lines | Finding | Concrete fix |
|---|---|---|---|
| F-1 | 3, 9, 54–57, 2709, 3289, 4552; paper fields 4541/4547/4553 | **"Cure 1" is not a cure.** Schatten-p keeps the hard threshold (`σ*_m = 0` when `λ_m ≤ τ`), and no theorem shows it lifts rank. Machine-checked on the module's own K₂ spectrum `(1, −1)`: the Theorem 3.3 optimum is `(2, 0)` for every `t > 0`, and `p = 3, γ = ½, τ = −1` is also rank 1. Line 4290 already says "Both Full-Rank Cures". | Retitle Family 3 as two full-rank cures plus a Schatten-p generalisation. Drop "Cure 1" from the docstring, NodeMeta title and paper fields. Add a HARD BOUNDARY line that the threshold persists. |
| F-2 | 62–67, 3679–3688, 4582 (vs 2744–2745, 3566) | **Factor of N between 3.7 and 3.8, and they only meet at `D = N`.** The headline force `+α C⁻¹ z` is the gradient of `−(αN/2) log det C`. Its fixed points satisfy `(τI − K)G = αN·I`, not the `αI` of 3.7. The normalisation matching `burgLogDetLoheEnergy … α` is item 2, force `(α/N) C⁻¹ z`. For `D < N` the Gram is singular (outside 3.7's `σ > 0` domain); for `D > N`, `det C = 0` (3.8's hypothesis fails). | State which item matches 3.7 and that item 3 corresponds to `αN·I`. Add the `D = N` caveat to HARD BOUNDARY. Optionally add a bridge lemma `det (gramMatrix z) = N^D · det (nematicCov z)` for `D = N`. |
| F-3 | 1727–1728, 45–46 (statement 1729–1733) | **Theorem 2.5 docstring item 3 does not exist in the statement.** The theorem has two conjuncts and no `hK` or `0 < N`. The header repeats the `σ*` form. The NodeMeta title is accurate. | Delete item 3, or add the conjunct with `0 < N`, `0 < γ`, `hK`. |
| F-4 | 4038, 4043–4044 (statement 4045–4060) | **Theorem 4.6's participation-ratio claim is unstated and false as written.** There is no `participationRatio` and no unit-norm hypothesis in the statement. Machine-checked counterexample: `zL = ½(e₁, e₂)`, `zR = (e₁, e₁)` gives `PR(e) = 50/41 < 4/3`, the harmonic mean. It holds under unit norms. The NodeMeta title is accurate. | Remove the PR wording, or add a conjunct under `∀ i, normSq (zL i) = 1 ∧ normSq (zR i) = 1`. |

### P2 — Minor polish / suggestion

| ID | Lines | Finding | Fix |
|---|---|---|---|
| F-5 | 4186 | Energies are `3/4 < 1` (machine-checked), not `−3/8 < 0`. The Lean inequality is right. | Correct the numbers. |
| F-6 | 2192–2194, 4527 | "Unique minimiser is rank-1 consensus" needs Theorem 2.2; 2.8 only supplies its hypothesis and `waterfillGram = 1⊗1`. | Say "hence by Theorem 2.2", or add the conjunct. |
| F-7 | 2424–2429, name | 2.9 says "unique" `τ_c` but only existence is stated. "Breaks collapse" means the Fiedler mode is active; the centred optimum can still be rank 1 (on K₂ it is). `Gc` is existential, so its closed form is hidden. | Reword; optionally expose `Gc`. |
| F-8 | 1188, 1198 | `toMatrixℂ (2 • (−t))` lies in the tangent space at `U_{i₀}`, not in `𝔰𝔲(2)`. Existence of the constrained gradient is not a conjunct. | Reword; optionally add the existence conjunct. |
| F-9 | 74, 3827, 4613 | `dir_svd_unit` resolves to nothing in this worktree. | Define or remove. |
| F-10 | 152–154 vs 2723–2724 | `schattenLoheEnergy` at `p = 2` equals `matrixNematicLoheEnergy` with `γ ↦ Nγ`. This is consistent with `γ_t(½) = γ_Nys/N` but undocumented. | Add one line on the convention. |
| F-11 | 82–86, 97–98 | HARD BOUNDARY contains positive assertions that are true but unproven (vertex-transitive coincidence, `G = ZZᵀ` equivalence, "iff `meanVec z = 0`"). | Mark as remarks. |
| F-12 | 1492, 3173 | "Nonnegative gap identity for every G/σ": the identity holds for all, nonnegativity only on the PSD / `σ ≥ 0` domain. | Reword. |
| F-13 | 200–213, titles | "Diffusion Nyström" objects are the positive spectral part of `K`. There is no Markov normalisation, no out-of-sample map, and no link to `ZeroNNFrontier.nystrom_operator_lipschitz`. | Say so in the definitions. |
| F-14 | Family 5 | The only graph witness has `N = 2`, so the "higher modes" clause of 2.7 and `k ≥ 2` in 2.6 are never exercised. | Add a weighted 4-cycle with alternating weights `a ≠ b`. |
| F-15 | 1446–1449, 3088–3090 | `∃!` bundles the `τ < max λ` bound inside the uniqueness predicate. | Split, for a cleaner statement. |
| F-16 | — | 120 lines exceed 100 characters. | Wrap if the repo lints for it. |

## Governance, hygiene and axiom verification

| Check | Result |
|---|---|
| `git status` / diff | Only `M Foundation.lean` (one import line, placed before `FrozenRootFlags`) and the new module. `generated/`, `Tools/`, `Meta.lean` and the allowlist are untouched. Unchanged after my checks. |
| Forbidden tokens (`sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `set_option`, `maxHeartbeats`, `implemented_by`, attributes, instances, notation) | None in code. The only hit is the word `sorry` in the header prose. |
| Registration | 37 public theorems, 37 NodeMeta records, exact bijection, `node_X` names match. 0 public lemmas; 41 private lemmas. Every public theorem has a docstring. |
| NodeMeta fields | All 37: `rung := 0`, `kind := .proven`, `imports := []`. 35 `.mathematics`, 2 `.rooted`. |
| Root flags | The two `.rooted` nodes (`nematicLoheEnergy_su2Energy_bridge`, `nematicLohe_quat_descent_eq_loheRHS_sub_nematic`) reach `spineRootedObjects`. None of the 35 `.mathematics` statements does, so nothing is under-flagged. |
| `gen_views` gates, run in memory without writing the registry | 2255 nodes (2218 + 37). 0 axiom-gate violations, 0 rung leaks, 0 root-flag violations. |
| Axioms | `#print axioms` on all 37, from the compiled `.olean` and again from source: `[propext, Classical.choice, Quot.sound]` every time. |
| Build state | Module `.olean` (22:28) and `Foundation.olean` (22:29) are newer than their sources. The build trace has no warnings. |

I did not run `lake build` or `lake exe gen_views`, since both write files; the registry refresh is still owed in the usual separate views commit.

The session was in plan mode, so I wrote the fix list to the harness plan file outside the repo (`~/.claude/plans/you-are-an-adversarial-snoopy-marshmallow-of-128df590-88d4-4b44-89e7-65b947fed143.md`). No repo file was modified.


---

# Round 2 Re-Audit: SpectralLoheNystromDuality.lean

**Verdict: PASS** (0 P0, 0 P1, 4 P2 — 1 carried from Round 1, 3 new; none blocking)

- **All four Round-1 P1s are resolved.** Each is fixed in the statement, docstring, header and NodeMeta title, and I re-derived the mathematics of every new conjunct.
- **F-5 through F-15 are resolved.** F-16 (line length) was outside the stated fix scope and remains open.
- **No new P0 or P1.** The seven modified or new statements (1.10, 2.1, 2.5, 3.1, 3.8, 4.6, 5.5) are correct, non-vacuous, and match their docstrings and titles.
- **The Lean is sound.** All 38 public theorems re-elaborate from source with exit 0, no errors and no warnings. Each depends only on `propext`, `Classical.choice`, `Quot.sound`.
- **Governance is clean.** Registration is 1-to-1, all in-memory `GenViews` gates pass, and the diff is the two expected files.

Audited source: sha256 `8b1f8d4b…f75c40c`, 5112 lines. Severity scale is the Round-1 scale.

## Disposition of Round-1 findings

| ID | Sev | Disposition | Evidence (current line numbers) |
|---|---|---|---|
| F-1 | P1 | **RESOLVED** | Schatten-p is a "generalization" everywhere; "Cure 1/2" now means entropic and Burg only. Threshold disclosed in HARD BOUNDARY 101–106 and the 3.3 docstring 3358–3359. |
| F-2 | P1 | **RESOLVED** | Normalization and `D = N` split documented at 66–73, 112–122, 3748–3758; new conjunct 4 at 3772. |
| F-3 | P1 | **RESOLVED** | Third conjunct added at 1775–1777, matching docstring 1767–1769 and header 47. |
| F-4 | P1 | **RESOLVED** | Unit-sphere PR conjunct added at 4153–4161, matching docstring 4131–4136 and header 82–83. |
| F-5 | P2 | **RESOLVED** | Line 4359 now reads `3/4 < 1` (recomputed: 0.75 and 1). |
| F-6 | P2 | **RESOLVED** | "hence by Theorem 2.2" at 2247–2249, 53 and title 4984. |
| F-7 | P2 | **RESOLVED** | 2.9 docstring (2483–2487) no longer claims a unique `τ_c` and adds the `N = 2` rank-1 caveat. The name `…_breaks_collapse` and existential `Gc` are kept (optional parts not taken). |
| F-8 | P2 | **RESOLVED** | "tangent space `T_{U_{i₀}} SU(2)`" at 1225; existence of the constrained gradient is now a conjunct (1236). |
| F-9 | P2 | **RESOLVED** | `dir_svd_unit` no longer appears in the file. |
| F-10 | P2 | **RESOLVED** | Convention `γ_mat = N·γ` documented at 2780–2782 (recomputed). |
| F-11 | P2 | **RESOLVED** | Marked as informal remarks at 93–96 and 129–130. See N-2 for one new instance. |
| F-12 | P2 | **RESOLVED** | "nonnegative on PSD / when `σ ≥ 0`" at 39–40, 1532, 3235, titles 4948 and 5003. |
| F-13 | P2 | **RESOLVED** | Definitions (232–234, 244–246) and HARD BOUNDARY (97–100) state positive spectral part only. `ZeroNNFrontier.nystrom_operator_lipschitz` exists (`ZeroNNFrontierTheorems.lean:1255`). |
| F-14 | P2 | **RESOLVED** | New Theorem 5.5 on `C₄(2, 1)`, lines 4588–4870, registered at 5104. |
| F-15 | P2 | **RESOLVED** | Bound split out of `∃!` in 2.1 (1487–1489) and 3.1 (3151–3153). |
| F-16 | P2 | **OPEN** | 291 lines exceed 100 characters (120 in Round 1). Not in the fix scope; not a gate. |

## Task 1: line-by-line verification of the P1 fixes

### F-1: Schatten-p is no longer called a cure
- **Wording:** all 22 occurrences of "cure" in the file were checked. None attaches to Schatten-p.
  - Header line 3: "SCHATTEN-p GENERALIZATION, FULL-RANK CURES (VON NEUMANN HEAT KERNEL, BURG RESOLVENT)".
  - Lines 56–61: "Schatten-`p` Power-Law Generalization & Two Full-Rank Cures", with "retaining the hard ReLU threshold".
  - Theorem 3.3 title (3351): "Schatten-`p` Generalization: Recovers General-`t` Positive-Spectral Diffusion Nyström".
  - NodeMeta titles 4997, 5003, 5009 and paper fields 4998, 5004, 5010: "Family 3 — Schatten-p Generalization"; 5009 adds "(retains hard cutoff)".
- **HARD BOUNDARY (101–106):** states it "is NOT a full-rank cure" and gives the K₂ example. I recomputed it: with spectrum `(1, −1)`, `σ_Nys = 2·(1, 0)^(2t)/1 = (2, 0)` for every `t > 0`.
- **Cures:** "Full-Rank Cure 1" is 3.4–3.5 and "Full-Rank Cure 2" is 3.6–3.8, consistently in docstrings, titles and paper fields.

### F-2: factor of N between 3.7 and 3.8
- **Conjunct 4 (3772):** `D = N → Matrix.det (gramMatrix z) = (N : ℝ) ^ N * Matrix.det C`. Correct: `G = ZZᵀ`, `C = (1/N) ZᵀZ`, so `det G = (det Z)²` and `det C = N⁻ᴺ (det Z)²`.
- **Normalization claim:** correct. At `D = N`, `−(α/2) log det G = −(α/2) log det C − (αN/2) log N`.
  - The unscaled barrier (item 2, force `+(α/N) C⁻¹ z`) therefore matches `burgLogDetLoheEnergy … α` and `(τI − K)G = αI`.
  - The trace-scaled barrier (item 3, force `+α C⁻¹ z`) matches `α·N` and `(αN)·I`.
  - I also checked the gradient independently: `∂ log det G / ∂z_{i₀} = 2 (Z⁻ᵀ)_{i₀} = (2/N) C⁻¹ z_{i₀}`.
- **Domain split:** documented in HARD BOUNDARY 112–122, the docstring (3748–3758), the header (66–73) and the title (5039).
- **Non-vacuity, machine-checked in memory:** at `z = ![![1, 0], ![0, 1]]`, `0 < det C` holds with `det C = 1/4`, and conjunct 4 yields `det G = 2² · 1/4 = 1`.

### F-3: Theorem 2.5 third conjunct
- **Statement (1775–1777):** `0 < N → 0 < γ → ∀ K hK, hK.eigenvalues = lam → (0 < waterfillSpectrum hK γ τ (π k) ↔ gammaCrit (hK.eigenvalues ∘ π) k < γ)`. This is the requested form and matches docstring item 3 and header line 47.
- **Correctness:** `waterfillSpectrum = (N/γ)·max(λ − τ, 0)` with `N/γ > 0`, so positivity is equivalent to conjunct 2.
- **Non-vacuity, machine-checked:** instantiates with `lam := hK.eigenvalues` and `rfl`.
- **Cosmetic:** `0 < N` is redundant because `k : Fin N`. Harmless.

### F-4: Theorem 4.6 PR conjunct
- **Statement (4153–4161):** under `0 < N` and `∀ i, normSq (zL i) = 1 ∧ normSq (zR i) = 1`, it gives three things:
  - the inverse-PR identity `1/PR(e) = ½/PR(L) + ½/PR(R) − (1/(4N²))‖G_L − G_R‖_F²`;
  - `2 / (1/PR(L) + 1/PR(R)) ≤ PR(e)`;
  - equality iff `gramMatrix zL = gramMatrix zR`.
- **Correctness:** on unit spheres `1/PR = ‖G‖_F²/N²`; dividing conjunct 2 by `N²` gives the identity, and the bound and iff follow. The Round-1 counterexample (non-unit norms) is now excluded by the hypothesis.
- **Non-vacuity, machine-checked on the Theorem 5.4 ensemble:** `PR(L) = 2`, `PR(R) = 1`, harmonic mean `4/3`, `PR(e) = 8/5`, and strictness follows from the theorem's own iff.

## Task 2: independent audit of modified and new statements

| Theorem | Result |
|---|---|
| 1.10 `nematicLohe_quat_descent_eq_loheRHS_sub_nematic` | Correct. New conjunct `IsConstrainedGradientFor f (q i₀) (projTangent (q i₀) g)` proves existence, so the `∀ t` clause is visibly non-vacuous. Signs and the `2 •` factor are unchanged. |
| 2.1 `spectral_waterfilling_threshold_exists_unique` | Correct. `(∃! τ, mass = γ) ∧ (∀ τ, mass = γ → ∀ hne, τ < sup' hne lam)`. The bound conjunct instantiates. |
| 2.5 `waterfilling_mode_activation_iff` | Correct; see F-3. |
| 3.1 `schatten_waterfilling_threshold_exists_unique` | Correct, same shape as 2.1. Theorem 3.6 rightly keeps `∀ m, lam m < τ` inside `∃!`, because the resolvent equation has other roots between poles. |
| 3.8 `burg_logDet_sitewise_directional_deriv` | Correct; see F-2. Constants `(2/N)`, `−α/N`, `−α` recomputed. |
| 4.6 `bipartite_productSphere_frobSq_identity` | Correct; see F-4. |
| 5.5 `witness_C4_alternating_higher_modes` | Correct and non-vacuous; details below. |

**Theorem 5.5 detail.**
- `w₄` has weight 2 on edges 0–1 and 2–3, and weight 1 on edges 1–2 and 3–0. Every row sums to 3 and the graph is connected.
- I verified the four eigenvectors by hand and with numpy:

  | Eigenvector | Eigenvalue of `K` | Laplacian eigenvalue |
  |---|---|---|
  | `1` | 3 | 0 |
  | `vF₄ = (½, ½, −½, −½)` | 1 | 2 |
  | `(½, −½, −½, ½)` | −1 | 4 |
  | `(½, −½, ½, −½)` | −3 | 6 |

- The Fiedler value 2 is simple, and `vF₄` is unit-norm with zero sum.
- `gammaCrit … 1 = 3 − 1 = 2 = μ_F` and `gammaCrit … 2 = 4 + 2 = 6`.
- At `γ = 4`, `τ = 0`: mass is `3 + 1 = 4`, `σ* = (3, 1, 0, 0)`, support size 2, `PR = 16/10 = 8/5`.
- The proof invokes Theorem 2.6 at `k = 2` and Theorem 2.7 at `N = 4`. I also machine-checked that the witness hypotheses feed 2.7's higher-modes clause, giving `λ(π m) < 1` for `1 < m.val`.
- The `by decide` calls are kernel `decide` on `Fin 4` facts, not `native_decide`.

All 38 NodeMeta titles were re-read against their statements; none overclaims.

## New findings

No P0. No P1.

| ID | Sev | Lines | Finding | Fix |
|---|---|---|---|---|
| N-1 | P2 | 52, 4978 vs 4605–4606, 5107 | **`γ_crit(2)` means two things.** The header and the Theorem 2.7 title write `γ_crit(2) = μ_F` for `gammaCrit … ⟨1, hN2⟩` (1-indexed mode). Theorem 5.5 writes `γ_crit(1) = 2 = μ_F` and `γ_crit(2) = 6` (0-indexed, matching `gammaCrit`, 2.5 and 2.6). On C₄ the two titles read "= 2" and "= 6". | Change 52 and 4978 to `γ_crit(1) = μ_F`. |
| N-2 | P2 | 116–118 | **Unmarked informal assertions.** The new HARD BOUNDARY text asserts `gramMatrix z` is singular for `D < N` and `det(nematicCov z) = 0` for `D > N`. Both are true but not formalized (same class as F-11). | Mark as an informal remark. |
| N-3 | P2 | Family 5 | **New conjuncts have no in-file witness.** Theorem 4.6's PR conjunct and Theorem 3.8 (hypothesis `0 < det C` and the `D = N` bridge) are not exercised by any witness. Both pass the in-memory instances above. | Optionally add them to Theorem 5.4 or a small sixth witness. |

## Task 3: governance, hygiene and axiom verification

| Check | Result |
|---|---|
| Source re-elaboration (`lake env lean --stdin`, in memory) | Exit 0, no errors, no warnings, 38 s. |
| Axioms | `#print axioms` on all 38 from source: `[propext, Classical.choice, Quot.sound]` 38 of 38. The compiled-environment scan agrees. |
| `.olean` freshness | Module `.olean` (23:00:34) and `Foundation.olean` (23:00:54) are newer than the source (22:59:25). The Lake text hash of the current source, `fdb15c1ac059efa2`, equals the hash in the build trace. The trace log has no warnings. |
| Registration | 38 `theorem`, 0 public `lemma`, 41 `private lemma`, 38 `NodeMeta`. From the environment: 0 unregistered, 0 dangling, 0 duplicate, 0 `node_X` name mismatches; all 38 have docstrings. |
| NodeMeta fields | All 38: `rung := 0`, `kind := .proven`, `imports := []`. 36 `.mathematics`, 2 `.rooted`. |
| `GenViews` gates (`scan`, `rungLeaks`, `rootFlagViolations`), in memory | 2256 nodes (2218 + 38). 0 axiom-gate violations, 0 rung leaks, 0 root-flag violations. |
| `reachesSpine` | Both `.rooted` nodes reach a spine-rooted object. None of the 36 `.mathematics` statements does, so 0 under-flagged. |
| Forbidden tokens | Zero hits for `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `set_option`, `maxHeartbeats`, `implemented_by`. Also no attributes, instances, notation or macros. |
| `git status` | Only `M Foundation.lean` (one import line before `FrozenRootFlags`) and `?? Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean`. `generated/`, `Tools/`, `Meta.lean` and the allowlist are untouched. Both file hashes are unchanged after my checks. |

Two notes on these checks:
- The environment holds 44 public theorem constants for this module. The extra 6 are compiler-generated `*.congr_simp` lemmas for definitions, not source declarations.
- My in-memory copy of `Tools/GenViews.lean` emitted one deprecation warning (`String.trim`, line 27 of the tool). It is not in the audited diff.

## Coverage and limits

- **Read in full:** the header, every definition, all 38 public statements and docstrings, all 38 NodeMeta records, and the proof bodies of 1.10, 2.1, 2.5, 2.6, 2.7, 3.1, 3.2, 3.3, 3.8, 4.1–4.6 and 5.1–5.5.
- **Kernel only:** the private helper lemmas and the long proof bodies of 2.8, 2.9, 3.4 and 3.7.
- **No textual diff against Round 1:** the file is untracked, so "modified" was established by re-reading every statement against the Round-1 report.
- **Not run:** `lake build` and `lake exe gen_views`, since both write files. `generated/registry.yaml` still has 2218 nodes and no entry for this module; the views refresh is still owed in the usual separate commit.

The session was in plan mode, so I wrote the optional P2 fix list to the harness plan file outside the repo (`~/.claude/plans/you-are-an-adversarial-fancy-flame-of-970a9a2a-ea3b-41a9-969f-867ece8ab9ae.md`). No repo file was modified.
