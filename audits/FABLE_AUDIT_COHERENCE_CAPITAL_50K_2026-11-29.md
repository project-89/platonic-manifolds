# Audit: 50,257-Word Coherence Capital Text Manifold (solver, tests, WikiText-103 benchmark, receipts, Findings)

**Date:** 2026-11-29 · **Auditor:** Claude Fable 5.2 · **Scope:** the six named files, plus the helpers they call (`zero_nn/procrustes.py`, `causal_nematic.py`, `gate20a_v2_directed_bipartite_gpu.py`)

## 1. Verdict

**FAIL (0 P0, 5 P1), plus 13 P2.**

The maths, the solver and the receipts hold: gradients are exact, the main arm reproduces bit-for-bit, and I found no leakage that invalidates a result. The five P1s are two missing baselines that change headline comparisons, test-set reuse in Part 2, five places where the Findings text disagrees with the receipts or code, and three unsupported inferences.

No repository file was modified. All checks ran in memory with bytecode and pytest caches disabled. The session was in plan mode, so I did not run the `agent_context_sync.sh` / `agent_registry_check.sh` scripts (they write), and the only file written is a short remediation plan at `~/.claude/plans/perform-an-independent-ruthles-typed-goose-of-88c8a76e-a055-4f94-ba43-1fd27c2399ae.md`.

**What I ran independently**

- **Tests:** 32 passed in 2.05 s.
- **Gradients:** finite-difference check of the solver's expressions for both the symmetric and Jordan-Wielandt forms; max error 8e-10.
- **Main arm rebuilt from cache:** `CC_dirJW_p0.5` (80 steps, seed 911) gives `gamma_self` 10292.31, logC 8.0417 → 18.3400, `n_spmm` 160, and GPT-2 held-out 0.714 / 0.95 / 0.800448 / 0.468005, identical to the receipt.
- **Independent float64 recomputation** of log C_p from the returned `U`, `W`: 18.340009, equal to the reported value; `gamma_self` matches.
- **Sentence arms re-run:** seven arms × three LLMs (GPT-2 L6/L12, Qwen L14). Top-10 and 2×2 values match the receipt for every order-sensitive arm; the v1.0 raw-pool Qwen cell (0.1075 / 0.3425) also reproduces.
- **Table check by script:** all 224 cells of the Part 2 table match the JSON. Part 1 tables, contrasts, Holm values and nearest neighbours were checked by hand and match. Part 1 is identical between v1.0 and v1.1 apart from wall times.
- **Two new baseline runs and one metric decomposition**, reported under P1-1, P1-2 and P2-1.

**Not done:** Lean was not rebuilt (commit `f24a8f7b4` exists, the file has 19 theorem/lemma declarations and no `sorry` by grep). I did not re-run G2/G3/G4, `CC_sym`, p=0.75/1.0, Part 1C at 50K, or the minimal-pair probes.

## 2. Findings

### P0 Critical

None.

### P1 Material

**P1-1. The "+87.50 pp rescue" is against a baseline with γ at the wrong scale.**
`bench_coherence_capital_50k_wikitext.py:105-128, 311-312, 363-364`; Findings lines 49, 51, 99-100.
- The baseline runs γ = 10 on the raw, unnormalised `SPPMI_sym`, where the solver itself reports a scale of about 20,008.
- I re-ran the same baseline function with γ = 20007.69 (30 steps, 64 s): uPR 210.3, Top-1 58.55%, Top-10 87.15%, MRR 0.684.
- `CC_sym_p0.5` gets 60.80% / 88.40% / 0.704 in 173 s. The real same-factor gap is about +1.25 pp Top-10, not +87.5 pp.
- The two contrasts also change two factors at once (symmetric → directed, fixed → self-tuned).
- **Fix:** add a scale-matched fixed-γ arm (or a γ sweep, or Frobenius-normalised input). Contrast `CC_sym_p0.5` against it. Reword the claim to "self-tunes γ and matches a scale-tuned fixed-γ Lohe"; remove "decisive rescue".

**P1-2. Part 1B omits the standard zero-drift baseline, which beats the method.**
Bench lines 402-461; Findings lines 53, 127-134.
- The comparison column says "Full re-solve required" and ">100,000× faster". The usual alternative is SVD fold-in, which also has zero drift by construction.
- I ran it on the same masked matrix and the same 500 words: 86.2% Top-1 / 99.6% Top-10 / 0.909 MRR at 0.25 ms/word, with a 19 s atlas build.
- The receipt for Coherence Capital insertion is 82.2% / 99.4% / 0.889 at 0.919 ms/word, with a 74.7 s build.
- The inductive atlas uses 60 steps (line 417) while the transductive reference uses 80 (line 339).
- **Fix:** add the fold-in row, state the −4.0 pp Top-1 gap, use one step budget for both atlases, and describe 0.0 drift as a design invariant, not a result.

**P1-3. Part 2 was iterated on the same 400 test sentences, then reported as strictly held-out.**
Bench lines 569-584, 647-656; both JSON receipts; Findings lines 57, 165-176.
- Between v1.0 and v1.1 the LLM target pooling changed, four arms were added (including the featured `ordered_uv_unif`), and the contrast family was replaced (Holm-6 → Holm-8).
- The v1.0 family's significant negative for the then-flagship arm (`cc_jw05_bath_vs_mean` −6.25 pp, `p_holm6` 0.003) is gone from the v1.1 family.
- The Findings disclose the pooling change but not the arm and family changes. There is no preregistration or dev split.
- The large effects will survive this; the Holm p-values are exploratory.
- **Fix:** freeze the v1.1 config and family, evaluate on unused test sentences from later articles, and label the current statistics exploratory.

**P1-4. Findings text disagrees with receipts or code in five places.**

| Findings line | Text | Receipt / code |
|---|---|---|
| 183 | Qwen Top-1 "10.75% → 94.50%" | Same arm (`cc_jw05__mean`) is 94.00%; 94.50% is `cc_jw10__mean`, which v1.0 does not have |
| 70 | 8,000/2,000 split "seed = 42" | `default_rng(12345)` (bench line 245) |
| 183 | Qwen Top-10 "capped at 34.25%" | v1.0 maximum is 37.75% (`pmi_svd__sif`) |
| 175 | "+17 to +28 pp order gain" | Same-atlas gains are +20.9, +19.9, +27.5 pp |
| 44, 69 | "49.15M WikiText-103 training tokens", "strictly train split" | A 49,152,000-token random-chunk pool, 41.3% of the 119,085,169-token train split (train-only is true) |

Also unreceipted: "`||h[0]|| = 11,006.8` vs `~53`" (lines 62, 183) is in neither JSON. I measured 11,071.7 vs 59.0 on the first test batch, so it is right in substance.
**Fix:** correct the five lines and write the norms into the receipt.

**P1-5. Three inferences go beyond the data.**
- **Line 63, 198:** "confirming that Tier-3 compositional role binding requires non-abelian gauge transport (Organ 4A)". Ten role-swap pairs show this additive method fails; they say nothing about which mechanism is required.
- **Line 181:** "proving genuine cross-model semantic manifold recovery rather than lexical hashing". Every top arm is an order-invariant bag of tokens (`revCos` 1.0), and PMI-SVD is within 1 pp. The data shows that token-similarity structure transfers; the task itself is lexical.
- **Line 205:** "solves Organs 1–3". Tier-2 reaches 70–80% on full reversal and fails role swaps.
- **Fix:** state the observed results and mark the Organ 4 link as a hypothesis.

### P2 Minor / Optional

**P2-1. The 2×2 order metric mixes a corpus-wide offset with sentence-specific signal.** Bench lines 614-625.
I decomposed it for the re-run arms. "Centred" removes the leave-one-out mean forward-minus-reversed offset on both sides; "global only" scores with the mean offset alone.

| Arm | LLM | Reported | Centred | Global only |
|---|---|---:|---:|---:|
| `cc_jw05__ordered_uv_unif` | GPT-2 L6 | 71.0% | 85.0% | 23.0% |
| | GPT-2 L12 | 69.75% | 73.25% | 77.0% |
| | Qwen L14 | 80.0% | 77.5% | 96.25% |
| `cc_jw05__ordered_uv_sif` | GPT-2 L6 | 69.0% | 79.5% | 7.25% |
| | GPT-2 L12 | 55.25% | 69.25% | 5.25% |
| | Qwen L14 | 62.0% | 74.5% | 6.0% |
| `cc_jw05__ordered_causal` | GPT-2 L6 | 39.25% | 38.75% | 23.75% |
| | GPT-2 L12 | 37.75% | 34.75% | 52.25% |
| | Qwen L14 | 33.0% | 46.25% | 0.5% |
| Random atlas + UV phase (new control) | GPT-2 L6 | 72.5% | 67.5% | 90.5% |
| | GPT-2 L12 | 65.0% | 62.25% | 80.25% |
| | Qwen L14 | 55.75% | 64.25% | 39.75% |

- The headline survives: UV phase carries real sentence-specific order signal (73–85% centred).
- Insight 3 (line 185) is overstated: the uniform-vs-SIF "lift from 62.0% to 80.0%" on Qwen is 74.5% → 77.5% once centred.
- The `ordered_causal` negative holds for GPT-2; on Qwen it is mostly the global offset.
- A random atlas with UV phase scores 72.5% on GPT-2 L6, above the Coherence Capital atlas's 71.0%. The grid has no Tier-2 arm on a baseline atlas, so "Complete Apples-to-Apples Factorial" (line 146) is not complete.
- The order-invariant rows are floating-point coin flips, not measurements: the tie credit at lines 622/625 never fires. The receipt has `rand__mean` at 51.6 / 52.9 / 53.3%; my re-run gave 49.25 / 50.75 / 50.75%.
- **Fix:** report the centred metric, add a baseline-atlas Tier-2 arm, and score order-invariant modes as exact ties.

**P2-2. `monotone_legal` and `lean_bound_satisfied` cannot be false.** `sparse_coherence_capital.py:260-262, 472`; `gate20a…py` `compute_init_diagnostics`.
The history only ever receives accepted or unchanged values, and the cone bound holds for any unit-row matrix (it is true for the random and collapsed arms too). The underlying claim is sound: my float64 recomputation agrees. **Fix:** record an independent float64 log C per outer step.

**P2-3. The atlas is not converged.** Lines 339, 466-468.
At step 80 the per-step gain is 3.6e-5 to 7.9e-5 against `tol` 1e-7, with 320 accepted and 0 rejected updates. Step budgets differ by arm (80/60/60/50). **Fix:** report retrieval against step count and stop calling the state an equilibrium.

**P2-4. Dead `tol` in the symmetric solver.** Lines 249-251: both branches only break the backtracking loop. With `tol=1e9` it still ran all 400 steps.

**P2-5. Scale invariance is exact only up to input rounding.**
Bit-identical for power-of-two scales; about 1e-6 otherwise on a small float32 graph. Part 1C runs 8 steps with `inner_steps=1` (bench lines 470-472), not the production 80 and 2, and the Executive Summary omits this. The insertion uses absolute thresholds (lines 561, 575, 599), so it is not scale-free.

**P2-6. Test gaps.** `test_sparse_coherence_capital.py`.
Every solver call uses `dtype=np.float64` (lines 55-57, 71-79, 104-106, 133-135); production is float32. Inter-query drift is checked on row 0 only (118-123). Order-sensitivity thresholds are `< 0.99` (171, 184). There is no gradient test for this module and no edge-case test (odd `dim`, non-positive alignment, single-fibre tokens, `degree_norm` refusal).

**P2-7. Part 1B disclosure.** The 500 "unseen" words are among the 10,000 most frequent tokens (train count min 474, median 1,071). The PMI marginals were computed with them present; 5.3% of `SPPMI_dir` non-zeros touch them. This is second-order and does not leak geometry.

**P2-8. Statistics.**
- The 400 test sentences come from 7 articles (800 val from 13); the bootstrap treats them as independent.
- Single solver seed; p-value floor is 1/2001.
- "Significantly beats… +2.25 pp Top-1 (`p_holm8` = 0.0500)" (line 51) rests on 0.049976 from 2,000 permutations.
- The Top-1 gap to `G3_dir_svd` (−2.25 pp) has no contrast, while Top-1 against `G2` does.
- "Match or edge exact directed SVD" (line 56): the edges are +0.5 pp on L12 (2 sentences) and +0.17 pp on the 3-LLM mean, both untested.

**P2-9. Sentence hygiene.** Bench lines 157-181, 496, 725.
71 of 400 test and 173 of 800 val "clean" sentences start with a literal `<|endoftext|>`. For GPT-2, 84 of 400 reversed twins re-tokenise to something other than the reversed ids. `article_disjoint_splits: True` is hard-coded; I confirmed it is true (official splits, zero text overlap).

**P2-10. Role-swap distances are not like-for-like.** Bench lines 693 vs 707-714: Coherence Capital distances are uncentred, LLM distances are centred, so "45–61× smaller" (line 198) is not apples-to-apples. "1,039×" divides by a value rounded to one significant figure.

**P2-11. The sink is a known phenomenon and also affects GPT-2 L6.** I measured token-0 norm 2,988 vs 80 at GPT-2 L6, which explains its v1.0 → v1.1 jump (70.75% → 100%). "Discovery" overstates it.

**P2-12. The sentence-level bath is inert.** `frozen_bath` is +0.17 pp over SIF and −3.25 pp under plain mean, at 27× the latency. The winning arms are mean-pooled word vectors. The constants `rep_scale=2.0`, `order_weight=0.35`, `uv_omega_base=100` and phase span 4.0 are hand-set, and the UV rotation pairs arbitrary coordinates of a rotation-free atlas.

**P2-13. Provenance and small code items.**
- No builder script or hash for the `wt103_pool49m_*` caches; the JSON carries no code hashes.
- "Exact" SVD baselines are randomised (6 power iterations).
- Module docstring line 14 says `(2 N_eff)^2`; the code and line 309 use `N_eff^2`.
- `M_csr.eliminate_zeros()` (line 337) mutates a caller's CSR input.
- `frozen_bath` silently returns the SIF vector when `bath_cov` is `None` (line 703).

## 3. Verification Summary

| Area | Item | Result | Basis |
|---|---|---|---|
| **A** | Exact gradient, symmetric and Jordan-Wielandt | PASS | Derived by hand; finite differences agree to 8e-10 |
| **A** | Scale invariance | PASS with caveat | Bit-exact for powers of two; rounding-limited otherwise (P2-5) |
| **A** | Zero-slack acceptance | PASS | `>=` at lines 242, 420, 454; flag itself is vacuous (P2-2) |
| **A** | `gamma_self / N_eff` matching in insertion | PASS | `rep_coeff` equals the solver's coefficient in original scale; independent value 10292.31 |
| **A** | 0.0 anchor and inter-query drift, isolated-node guards | PASS | True by construction (pure function, per-row loop); guards at 561-562, 611-612 |
| **A** | Sentence modes | PASS | All five behave as documented; bath is empirically inert (P2-12) |
| **B** | 1A train-only SPPMI, 8,000/2,000 split, bootstrap, Holm-8 | PASS with one FAIL | Train-only pool confirmed; all Holm values recomputed; fixed-γ baseline unfair (P1-1) |
| **B** | 1B exclusion and frozen compass | PASS on leakage, FAIL on baseline | Rows and columns deleted before solving; compass fit on 8,000 train words only; fold-in baseline missing (P1-2) |
| **B** | 1C scale invariance | PASS | Receipt values correct; shortened config (P2-5) |
| **B** | Part 2 splits, extraction, grid, order scoring, probes | CONDITIONAL | Splits disjoint, right-padding and pooling correct; test-set reuse (P1-3); metric confound (P2-1) |
| **C** | Every table and claim against the JSONs | FAIL | All table cells match; five prose discrepancies and one unreceipted figure (P1-4) |
| **D** | Gap to `G3_dir_svd` | Mostly accurate | Table is honest; "match or edge" and the untested Top-1 gap overreach (P2-8) |
| **D** | `rand__mean` lexical hashing | Disclosed, overclaimed | Explanation is fair; "proving" is not (P1-5) |
| **D** | `ordered_causal` negative | Accurate | Confirmed; Qwen part is mostly global offset (P2-1) |
| **D** | Tier-3 role-swap ceiling | Negative honest, inference not | Necessity claim unsupported (P1-5); distances not like-for-like (P2-10) |
| **D** | Negation caveat | Accurate | Correctly framed as lexical |
