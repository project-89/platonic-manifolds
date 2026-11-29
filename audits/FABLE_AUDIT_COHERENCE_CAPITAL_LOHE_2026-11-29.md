# Audit: Zero-Parameter Coherence Capital Solver (`C_p(Z) = I_phi(Z) * PR(Z)^p`)

## Headline verdict

**CONDITIONAL PASS: 0 P0, 4 P1, 10 P2**

The maths, the solver, the isolation gates and every reported number hold up. The four P1s concern one mismatched baseline comparison, three overstated claims ("zero-parameter", the Lean link, the p=½ law), and missing tests for the headline laws.

No repository file was modified. All checks ran in memory with bytecode and pytest cache disabled; `git status` was identical before and after in both repos. The empty `FABLE_AUDIT_COHERENCE_CAPITAL_LOHE_2026-11-29.md` in the experiments folder was left untouched.

What I did not do: rebuild the Lean project, or re-run Parts 2 and 3 of the benchmark. Part 1 key cells were re-run and matched.

## Summary checklist

| Area | Result | Basis |
| :--- | :--- | :--- |
| A. Maths and algorithm | PASS | Gradient, `gamma_auto`, p=½ bound and maximiser, virial identity, τ\*(p) equation and Burg gradient all confirmed numerically; backtracking is monotone by construction; P2 guard gaps only |
| B. Code, tests, hygiene | CONDITIONAL | 17/17 tests pass; no path leaks in the two named files; headline laws have no test (P1-4) |
| C. Leakage and fairness | CONDITIONAL | 0.0 drift confirmed; train-only pipeline confirmed; val-only selection confirmed; anchor family mixes readouts (P1-1) |
| D. Statistics | PASS | Bootstrap, sign-flip and Holm code read; all Holm values recomputed by hand and match; P2 notes only |
| E. Numeric fidelity | PASS | Every table cell, CI, p-value and prose figure matches the JSON; both SHA-256 hashes match; Part 1 reproduced exactly |
| F. Claims and Lean | CONDITIONAL | All 12 cited Lean names exist, no `sorry`; scope overstated in three places (P1-2, P1-3) |

## What I verified independently

- **Tests:** 17 passed (7 + 10) in 1.94 s; the Coherence Capital file also passes under `PYTHONHASHSEED=99999`.
- **Hashes:** module `2ce54941…e6f6` and bench `c5c0f99c…e5bf` match the current files and the JSON.
- **Hash-seed invariance:** `Kt_tt`, `Kt_at`, the N=200 prefix graph and the p=0.5 solver output are bit-identical under seeds 0, 99999 and 12345.
- **Reproduction:** `nystrom_t=0.5` and both `coherence_capital` arms (p=0.5, p=1.0; symLOO and anchor_eq) reproduce the JSON to every printed digit, including `gamma_self`, capital values and rejected-step counts.
- **Gate 0C:** the six Cohort B baselines match `results_r3d_v3_2_spectral_duality.json` to 5 decimals.
- **Splits:** 900/241/388 with zero subject overlap between train, val and test; Cohort B max out-of-fold ECFP4 is 0.395062, asserted per fold.
- **Drift:** 0.0 other-row drift on a separate 500-anchor, 200-query test with multi-threaded BLAS; a query subset gives bit-identical rows to the full batch.
- **Analytic laws** (random symmetric K, N=12):
  - p=½: `C(G*)` equals `N·‖K₊‖_F` to 1e-13, `gamma_auto(G*)` equals `Tr(K₊)` to 1e-14, and 20,000 random feasible G stay below the bound.
  - Virial identity: exact for p in {0.3, 0.5, 1.0, 1.7}.
  - τ\* equation: KKT residual ≤ 3e-15 for p in {0.25, 0.5, 0.75, 1, 2}, with the claimed sign pattern.
  - Burg gradient: finite-difference error 1.5e-9.
- **Warm-in:** used in 93 of 200 zero-diagonal graphs, no failures. Among 900 random indefinite matrices, the solver raised 99 times and all 99 were genuinely basin-less (no false negatives).

## P0 findings

None.

## P1 findings

### P1-1. The "anchor_eq" contrast family compares against a symLOO Nyström baseline
Three of the six contrasts in the anchor family use `nystrom_t=0.5` in its symLOO readout (`bench…py` lines 1147, 1148, 1151). The headline "+1.49 pp" edge for `coherence_capital_p=1.0__anchor_eq` comes from one of them.

I built the matched Nyström anchor arm (train rows from the eigenvectors, test rows unchanged). It scores 68.66% test Top-10, against 68.14% for symLOO.

| Contrast (test Top-10) | Reported, vs symLOO Nyström | Matched, vs anchor Nyström |
| :--- | :--- | :--- |
| p=1.0 anchor, seed 42 | +1.49 pp, p = 0.091 | +0.98 pp, CI [−0.40, +2.73], p = 0.20 |
| p=1.0 anchor, 5-seed mean | +1.11 pp, p = 0.20 | +0.60 pp, CI [−0.71, +2.27], p = 0.43 |
| p=0.5 anchor, seed 42 | +0.52 pp, p = 0.53 | 0.00 pp, p = 0.96 |

Nothing changes significance, but about half the headline margin is a readout effect.

**Fix:** add a `nystrom_t=0.5__anchor_eq` arm and point those three contrasts at it, or move them out of the family and label them cross-readout. Replace "+1.49 pp" in sections 1, 3.4 and 6.6 with the matched figure.

### P1-2. "Zero-parameter" and "zero retuning #1" overstate the role of p
- p is a tuned exponent. On 5-LLM the grid spans 48.25% (p=0.25) to 68.87% test Top-10, and p=0.5 was chosen on validation.
- On Cohort B there is no validation split. The headline arm is p=1.0, the value that validation did not select; the selected p=0.5 transfers at 37.98%, sixth of eight and significantly below `nys_t05` (p_holm = 0.04).
- The parent results file contains a stronger eigendecomposition baseline on the same cohort, `tikh_nys_t00` at 41.10%, which is omitted here.
- "Edges `tikh_resolvent`" has no contrast behind it.

Section 6.3 does disclose the p trade-off, and the Holm family covers both p values, so the statistics are sound. The title, section 1 and "Key Cross-Domain Insight" are what overreach.

**Fix:**
- Describe the family as having no coupling-strength parameter and one exponent with two canonical values.
- Report p=0.5 as the zero-retuning transfer, or pick p by inner CV on training folds.
- Add `tikh_nys_t00` as an arm, plus contrasts of p=1.0 against it and against `tikh_resolvent` (Holm m = 11).

### P1-3. The Lean link and the p=½ law are stated more strongly than what is proven or implemented
- **Capital.lean:** it defines `capital (Iφ ρ : ℝ) := Iφ * ρ` over abstract reals and documents ρ as a composite structural richness, not the participation ratio. Its header says the ascent law is not proven there. "Literal `Capital.lean` C = I_φ·PR" and "canonical form" are therefore a new modelling choice.
- **The three laws:** the gradient, the p=½ bound, the virial identity and the τ\* equation are not Lean theorems. They are correct, but as paper derivations.
- **Law 1 "achieved with zero eigendecomposition":** the optimum `G* = N·K₊/Tr(K₊)` belongs to the trace-only relaxation. The solver works on unit rows with rank ≤ D and does not attain it. In my D=N check it reached 98.6% of the bound with `gamma_self / Tr(K₊)` = 1.04; the benchmark's own ratios run from 0.750 to 1.095.
- **Growth.lean:** `localSpawnEnergy_ge` and `_foc` cover scalar phases on S¹ with attraction only. The insertion routine is on S^{D−1} with a nematic repulsion term, so the citation is an analogy.

**Fix:**
- Docstring and section 1: "instantiates `capital` with ρ := PR(Z), a modelling choice not made in Capital.lean".
- Mark the laws as analytically derived and numerically verified.
- Reword law 1 as a relaxation bound that the solver approaches.
- Cite Growth.lean as an analogy.

### P1-4. The headline analytic laws have no test
`tests/test_coherence_capital.py` covers monotonicity, scale invariance, the gradient, drift, guards and collapse escape. It has no test for the p=½ bound and maximiser, the virial identity, or the τ\* equation, and the Burg gradient is never finite-differenced. The monotonicity test also relies on the solver's self-reported history apart from the final state.

**Fix:** add four tests:
- **p=½ bound:** `C(G*) == N·‖K₊‖_F`, random feasible G below it, and `gamma_auto(G*) == Tr(K₊)`.
- **Virial identity:** `Σ E_loc == (p−1)·I_phi` for several p.
- **τ\* equation:** KKT residual for p in {0.25, 0.75, 1.0}.
- **Burg gradient:** finite-difference check.

## P2 findings

1. **Contrasts run on the best of five seeds.** Seed 42 gives the maximum test score for p=0.5 symLOO (68.87%, mean 68.54%) and p=1.0 anchor (69.64%, mean 69.26%). On 5-seed means, p=0.5 against Nyström is +0.39 pp (p = 0.57).
2. **Scale-invariance advantage is only against fixed-γ, fixed-step Lohe.** Nyström is scale-invariant in exact arithmetic and `Tr(K₊)` rescales with K; neither was stress-tested. Section 6.6 lists this as "statistically significant" with no test behind it.
3. **Table 4.2 at N=200.** The bolded 16.70% is not the row best; `nematic_g=10` scores 17.42% and beats both Coherence Capital arms. The text does not say so.
4. **Section 6.1 condition is wrong.** The solver does not succeed "whenever λ_max(K) > 0". `diag(1, −10)` has λ_max = 1 and is correctly rejected, as is D=1 with an antipodal start. The real condition is that I_phi can be positive on unit rows.
5. **"Virial equilibrium" is an identity.** It holds for every Z by the definition of `gamma_auto`. Separately, τ\* < 0 activates negative-eigenvalue modes too (rank 11 with 6 positive modes at p=1), so "whitening across positive modes" in law 2 is too kind; section 6.2 has it right.
6. **Guard gaps:**
   - Scaling by 1e160 or 1e-170 fails with a misleading error because the Frobenius norm overflows or underflows, contrary to the comment at lines 270–271.
   - p=400 raises a raw `OverflowError`.
   - The insert functions do not validate `tol`.
   - With `center_K=True`, zero query rows come back as unit vectors, not zero.
7. **`converged=True` is set on line-search failure and on small step size.** With `tol=1e-2` it reports converged at a relative gradient of 0.03.
8. **Hygiene.** The bench hard-codes an absolute home path at line 63; the solver and its test are untracked in git; `zero_nn/__init__.py` does not export the module.
9. **Evidence missing from the artifact.** The JSON records only `pythonhashseed: "0"` and no graph hashes; Gate 0C is not asserted in code.
10. **Statistics notes:**
    - p = 0.0001 is the Monte Carlo floor, so p_holm of 0.0009 and 0.0010 are upper bounds.
    - A single 16-test family on 5-LLM would give 0.0016 with no decision changed.
    - The Cohort B sign-flip treats clusters as exchangeable although CV training sets overlap.
    - The "+8.60 to +10.10 pp" range in section 6.6 omits +5.27 pp (p=0.5 against `lohe_g10` on Cohort B).
    - "#1 overall" is by 0.11 pp of balanced accuracy (not significant), and `burg_lohe_a3` has the higher macro-F1.

The fix list for all P1s and P2s is also saved at `<home>/.claude/plans/you-are-conducting-an-generic-wind-of-15aa8512-c901-4348-a9e3-6e1d86a548df.md`, outside both repositories.


---

# Round-2 Verification Audit (v1.1.0)

## Headline verdict

**PASS: 0 P0, 0 P1, 7 P2**

All four Round-1 P1 findings are closed, and the whole benchmark reproduces. I re-ran it end to end in memory (file write removed) and all 1,342 non-timing values in the v1.1.0 JSON matched with zero differences. The seven P2s are wording, labelling and edge-case items; the one I would fix before circulating is a false statement about Cohort B in section 6.2 (P2-1).

No repository file was modified. The five deliverables have the same SHA-256 before and after, and nothing under the experiments folder or `platonic-manifolds` was written during the audit. Bytecode and pytest cache were disabled throughout.

Not done: the Lean project was not rebuilt. I checked names, `sorry` tokens and the file headers only.

## Round-1 P1 and P2 closure table

| Item | Status | Evidence |
| :--- | :--- | :--- |
| P1-1 matched `nystrom_t=0.5__anchor_eq` | CLOSED | Arm exists and passes the isolation gate. All 6 anchor contrasts and both 5-seed anchor contrasts point at it. Headline is now +1.29 pp (seed 42, p_holm = 0.4908) and +0.91 pp (5-seed, p_holm = 0.7867), both non-significant. Reproduced exactly. See note below. |
| P1-2 exponent calibration, `tikh_nys_t00`, Holm m = 11 | CLOSED | Title and section 1 now say no coupling-strength parameter and one exponent with two canonical values. p = 0.5 is reported as the val-selected transfer (7th of 9); p = 1.0 is labelled as not selected. `tikh_nys_t00` reproduces the parent file (0.41103). All 11 Holm values recomputed by hand and match. |
| P1-3 Lean, relaxation and analogy claims | CLOSED | Docstring and section 1 match the `Capital.lean` header (ρ abstract over ℝ, ascent law not proved there). Laws are marked as derived and numerically verified, not Lean theorems. Law 1 is a relaxation bound the solver approaches. `Growth.lean` is cited as an analogy. All 12 cited names exist; no `sorry` in the four files. |
| P1-4 four law tests and external monotonicity | CLOSED | All four tests exist and pass, plus an external step-budget monotonicity check. They test the right claims; P2-5 covers what they do not exercise. |
| P2-1 5-seed-mean contrasts | CLOSED | Four contrasts added and reproduced; section 3.3 says seed 42 sits at the top of the range. |
| P2-2 scale-invariance framing | CLOSED | Framed as numerical invariance against fixed-γ, fixed-step Lohe, "not a hypothesis test"; Nyström caveat added. |
| P2-3 Table 4.2 N = 200 bolding | CLOSED | 17.42% is bolded and the text says it beats both Coherence Capital arms. |
| P2-4 section 6.1 basin condition | CLOSED | Now "necessary but not sufficient", with the `diag(1, −10)` example and a test. |
| P2-5 virial and τ\* wording | CLOSED | Called an identity for every Z; τ\* < 0 text mentions negative modes. |
| P2-6 guard gaps | CLOSED | Scales 1e-170 and 1e160 (and 1e±300) give identical Z. p = 1000 raises a clean `ValueError` in the value, gradient and solver paths. `tol` is validated in both insert functions. Zero rows return zeros with `center_K=True`. |
| P2-7 `converged` and `stop_reason` | PARTIAL | `stop_reason` and `final_rel_grad` are added and correct. `tol=1e-2` still returns `converged=True` at relative gradient 0.029 (P2-3 below). |
| P2-8 hygiene | PARTIAL | No `<home>/` path in any of the five deliverables; the repo path-leak test passes. Solver and test are still untracked and not exported (P2-7 below). |
| P2-9 graph hashes and Gate 0C | CLOSED | Both hashes are in the JSON and reproduce under `PYTHONHASHSEED` 0, 12345 and 99999. Gate 0C is asserted in code over 7 baselines, max difference 0.0. |
| P2-10 statistics notes | CLOSED | Monte Carlo floor and overlap caveats are present; the pooled-16 figure (0.0016) is correct; the range is now +5.27 to +10.10 pp; "#1" is gone and `burg_lohe_a3`'s higher macro-F1 is stated. |

**Note on P1-1.** The matched Nyström anchor arm scores 68.35%, not the 68.66% I recorded in Round 1. I could not reproduce my Round-1 figure. The bench's construction (rows = U·λ^½) gives 68.35% in both float32 and float64. Passing the anchors through the same clamped map as the queries gives 68.25%. Treat the Round-1 matched deltas (+0.98, +0.60, 0.00) as superseded by +1.29, +0.91 and +0.31. No variant reaches significance.

## Summary checklist

| Area | Result | Basis |
| :--- | :--- | :--- |
| A. Maths and algorithm | PASS | 720 consecutive-step capital comparisons recomputed in plain numpy, none decreasing. p = ½ bound and maximiser hold to 1e-14; 20,000 feasible G (half near the maximiser) peak at 0.99999999 of the bound. Virial identity is exact. Both solvers' inline gradients match finite differences (1e-9 and 6e-11). |
| B. Code, tests, hygiene | PASS | 21/21 tests pass (11 + 10) in 1.09 s, also under `PYTHONHASHSEED=99999`. No path leaks. P2-3, P2-4, P2-5 and P2-7 apply. |
| C. Leakage and fairness | PASS | Zero subject overlap across the 900/241/388 split. No scaffold-cluster overlap in the 10 Cohort B folds I checked. Drift is exactly 0.0, and a query subset is bit-identical to the full batch. Every contrast now compares matched readouts. |
| D. Statistics | PASS | Holm values recomputed by hand for all four families (m = 10, 6, 4, 11). Contrasts reproduce with the same seeds. |
| E. Numeric fidelity | PASS | Every table cell, CI, p-value and prose figure matches the JSON, except the one slip in P2-6. Both file hashes and both graph hashes match. |
| F. Claims and Lean | PASS | Claims are calibrated to what the Lean files state. P2-1 and P2-2 are the remaining claim issues. |

## P0 findings

None.

## P1 findings

None.

## P2 findings

### P2-1. Section 6.2 says Cohort B has n_pos > dim; it does not
The text lists Cohort B among the cases where "n_pos > dim" and p = 1.0 therefore performs well. On all 100 folds the training graph has 161–182 positive eigenvalues, always below dim = 192. So Cohort B sits in the regime where the text says p = 1.0 over-whitens, yet p = 1.0 is the best arm there (41.32% against 37.98%). It also breaks the "D ≤ N/3" rule of thumb (192 against about 159).

**Fix:** remove Cohort B from that list and restate the guidance from the data. Over-whitening appeared at dim/n_pos = 1.64 (N = 200) and not at about 1.09 (Cohort B). Record n_pos per fold in the Part 3 diagnostics.

### P2-2. The reported γ_Nys is not the Tr(K₊) of law 1
`water_filling_diagnostics` drops the top stationary eigenvalue, which is 1.000000 on every graph here. The reported γ_Nys is therefore Tr(K₊) − 1. Law 1 uses the full trace and the solver does not deflate.

| Graph | Reported ratio | Ratio against full Tr(K₊) |
| :--- | :---: | :---: |
| 5-LLM, D = 256 | 0.988 | 0.967 |
| Prefix N = 200, D = 128 | 1.095 | 1.003 |
| Prefix N = 450, D = 128 | 0.988 | 0.951 |
| Prefix N = 900, D = 128 | 0.750 | 0.734 |
| Cohort B, mean of 100 folds | 1.038 | 1.002 |

The quoted range "0.750 to 1.095" becomes 0.734 to 1.003. No retrieval number changes. On 5-LLM the solver reaches 95.07% of the bound N·‖K₊‖_F.

**Fix:** label the value as the non-trivial trace, or report both ratios.

### P2-3. `converged=True` at a loose tolerance (carried over)
The `step_tol` branch accepts a relative gradient up to `max(10·tol, 1e-3)`. With `tol=1e-2` the solver stops at relative gradient 0.029 and reports converged, which is the Round-1 example. No benchmark run is affected: all use `tol=1e-6`, stop on `max_steps`, and report `converged=False`.

**Fix:** use a gradient threshold that does not scale with `tol`, or document the rule.

### P2-4. dim = 1 raises "no reachable positive basin" when one exists
On S⁰ a row cannot move, so the outcome depends on the random signs. The solver raised on 58 of 127 non-negative zero-diagonal graphs at dim = 1, and on none of 473 at dim 2–5. For indefinite matrices at dim ≥ 2, none of 482 raises had a basin that a 60-restart ascent could find.

**Fix:** require dim ≥ 2, or word the error as init-dependent.

### P2-5. Three of the new law tests never call the module
The p = ½, τ\* and Burg-gradient tests check the formulas in plain numpy; the Burg gradient is retyped in the test. My own first-step check confirms the module's inline gradients are correct, so this is a coverage gap, not a defect. No test ties the solver to the bound it is said to approach.

**Fix:** add a solver-versus-bound test at D = N and a first-step direction test for the Burg solver.

### P2-6. Text slips
- Gate 0C lists `tikh_nys_t00 = 0.41100`; the JSON and the parent file say 0.41103.
- Section 5.2 names `tikh_resolvent` among the "top three baselines"; the third is `rawknn` (40.60% against 40.58%).
- Section 4.1 says "13–15 significant digits"; p = 0.5 holds to 9.59e-13, about 12.
- The bench docstring and prints still say "Zero-Parameter" and "Zero-Retuning" (lines 3, 20, 561, 844, 1404, 1406).

### P2-7. Hygiene carried over from Round 1
- `zero_nn/coherence_capital.py` and `tests/test_coherence_capital.py` are still untracked in git.
- `zero_nn/__init__.py` does not export the module.
- The Round-1 audit file in the experiments folder has a local home path on line 117.

---

The fix list is also saved, outside both repositories, at `~/.claude/plans/you-are-conducting-the-typed-graham-of-613a4fe5-0a2f-41f1-a631-a1e4292301b5.md`.
