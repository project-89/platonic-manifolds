# Experiment R-X10 — Pre-Run Adversarial Review Archive

Independent cold-start read-only adversarial reviews conducted prior to locking the pre-run source commit (`PIN`) and executing the confirmatory R-X10 suite.

---

## Round 1 — Cold-Start Adversarial Review (`gpt-6.3-astra`, `reasoningEffort: xhigh`)

- **Reviewed bundle SHA-256 (12 files):** `83990c547d894f8af6dcc9b733865c137063214106feada46160b3d6ebb3bd28`
- **Lean source SHA-256:** `24c60a078af967e20ff511dcf3daddd7fa2a22730b89ca684cbc41b1c88d1c60`
- **Foundation pin:** `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`
- **Verdict:** **REVISIONS REQUIRED** (`0 P0, 4 P1, 4 P2`)

### Verbatim Review Report (repo-relative path links)

#### Story Emerging from the Review

**REVISIONS REQUIRED.** The central idea is promising, and the mathematical proof of continuous improvement holds up under independent verification. The main problem is that the experiment can mistake rejection of false observations for successful avoidance of collapse, even when distinct symbols remain nearly indistinguishable. The statistical procedure can also produce misleadingly strong evidence, and one classical competitor is weakened by inconsistent optimization. Repair those issues and narrow the mathematical claims before locking the experiment.

#### Technical Details & Findings

**Review scope:** Independent, read-only Round 1. No confirmatory experiment was run. All numerical investigations used nonproduction fixtures, except the permitted structural verification of split construction.

File citations below are relative to `platonic-manifolds/experiments/geometry_of_number/`.

##### P0 — Critical blockers

**None identified.** I found no broken Lean derivation, reversed composition, incorrect live-flow gradient, production seed overlap, or direct answer leakage into the implemented dynamics.

##### P1 — Major blockers

###### P1-1. The protocol claims stronger thermodynamic dominance than Lean proves

**References:** `faithful_crystal/PROTOCOL.md:15-27`, `faithful_crystal_proof/FaithfulCrystal.lean:321-341`, `faithful_crystal_proof/FaithfulCrystal.lean:549-556`.

The theorem establishes a strict ordering of the **InfoNCE penalty alone**. Equal edge alignment does not establish equal maintenance, weighted alignment, centering, or Nematic penalties. Those terms can overturn the claimed total-capital ordering.

The theorem also requires every shadow site to belong to an exact collision cluster. The empirical indicator requires only one near-colliding pair.

There is a smaller numerical qualification. At $c_{\max}=0.5$, the sufficient bounds for $m=2$ are 5.278 and 5.991 for the two composite rings. The stated 3.89 and 4.61 use $m=3$. The locked temperature still exceeds both bounds.

**Required fix:** Restrict certification to the conditional InfoNCE penalty gap, identify the assumed cluster sizes, and retain total-capital dominance and empirical collapse avoidance as hypotheses. Alternatively, prove the additional inequalities needed for total-capital dominance.

###### P1-2. The corrupted-world shadow indicator confounds collision with fitting lies

**References:** `faithful_crystal/PROTOCOL.md:54`, `faithful_crystal/score.py:284-302`, `faithful_crystal/score.py:711-737`.

`obs_align` averages all observations, including deliberately false ones. Successful lie rejection therefore lowers the statistic required to detect collapse.

I reproduced this using the actual Nematic simulator on eight nonproduction A4 worlds, seeds `98031..98038`, 400 steps, two restarts. Seven worlds had true-edge alignment above 0.98 and maximum off-diagonal cosine above 0.90. All seven escaped the shadow flag.

An independent exact quotient-action check confirmed the problem.

| Nonproduction fixture | Held alignment | Maximum cosine | Observed alignment | `is_shadow` |
|---|---:|---:|---:|---:|
| A4 cyclic quotient | 1.000 | 1.000 | 0.875 | 0 |
| S4 sign quotient | 1.000 | 1.000 | 0.750 | 0 |

These are genuine collapsed group actions. Their correctly rejected false transitions conceal the collapse.

**Required fix:** Use true-observed-edge alignment in the post-hoc shadow diagnostic for corrupted worlds. Preserve the existing all-observation indicator as a secondary diagnostic, and add a regression test using exact quotient actions. Keep truth masks entirely outside the simulator.

###### P1-3. Bootstrap inference lacks the claimed finite-sample protection

**References:** `faithful_crystal/PROTOCOL.md:59-62`, `faithful_crystal/score.py:371-475`, `faithful_crystal/score.py:601-614`.

The stratified standard error and bootstrap centering are implemented correctly. The procedure remains approximate and can be substantially anti-conservative with discrete, skewed paired differences.

I checked a zero-mean null using differences attained by actual short nonproduction live-versus-frozen simulations. Let the F13 difference take values $(1,2,-16)/78$ with probabilities $(16,16,3)/35$, and let F19 differences be zero.

- Both strata have zero expected difference.
- The probability of observing exactly eight of each positive F13 value is **0.04682**.
- Using the registered Gate 3 bootstrap seed `4204`, the example returns `p_raw ≈ 0.000020`.
- Across every ordering of those balanced observations, the eight-test Holm-adjusted value is at most **0.000960**.

This is a mathematical counterexample to finite-sample calibration using attainable metric values. It does not estimate the actual false-positive frequency of the locked production generator.

The zero-variance sign fallback also changes the tested hypothesis from a mean difference to sign balance.

**Required fix:** Prespecify a valid finite-sample mean test with justified bounds for confirmatory inference, or explicitly classify bootstrap inference as approximate and provide calibration under relevant skewed nulls. Keep the estimand consistent across zero-variance branches. Retain Holm correction.

###### P1-4. The classical IRLS competitor optimizes inconsistent objectives

**References:** `faithful_crystal/baselines.py:52-104`, `faithful_crystal/run.py:415-420`.

The site update subtracts a centering term but implements no advertised covariance spreading. Restart selection includes a Nematic penalty and omits centering. The last site update also leaves the returned operators fitted to the preceding sites.

On nonproduction S4 seed `98031`, using the registered five-restart Huber control with `delta=0.8` and seed tag `731`, the baseline’s own maximized restart objective deteriorated from `-8.8642` at iteration 20 to `-10.1917` at iteration 60. Re-fitting the final operators alone improved that objective by `1.4596`.

The registered comparator can therefore lose performance through its implementation independently of its underlying physical or statistical limitations.

**Required fix:** Define one consistent regularized IRLS objective, implement its site update with damping or objective-based acceptance, retain the best attained iterate, and refit final operators and weights. Apply the same corrected implementation to dev and evaluation.

##### P2 — Non-blocking improvements and caveats

1. **Explicitly document the Lean parameter mapping and cost reference.** `faithful_crystal_proof/FaithfulCrystal.lean:539-556`, `faithful_crystal/physics.py:64-76`, `foundation/Foundation/Rung0_Substrate/JointCoherenceAscent.lean:189`. The equivalent specialization is $\gamma_{2,\mathrm{Lean}}=\gamma_{2,\mathrm{Python}}/N$. Foundation integrates maintenance from 1 and Python from 0. The resulting constant offset preserves derivatives and within-world restart rankings. Correct the literal term-for-term equivalence wording.
2. **Narrow the S4 representation claim.** `faithful_crystal_proof/README.md:9`, `faithful_crystal/score.py:277-282`. The three tested power relations are necessary and insufficient to present S4. Commuting quarter-turns $A,B=A^{-1}$ satisfy all three while violating the actual cube relation $(A^2B)^2=I$. Describe `rel_err` as partial relation fidelity. The SO(2) comparison also changes representational dimension.
3. **Complete protocol parity.** `faithful_crystal/PROTOCOL.md:40`, `faithful_crystal/world.py:287`, `faithful_crystal/score.py:620-625`. F19 shock uses `0.85` versus registered `0.84`, although both round to 16 edges. Gate 3 omits the promised paired maximum-cosine diagnostic against Nematic. Betrayal sampling is uniform over clean edges, with no verification that selected bonds remain strong.
4. **Qualify Huber suppression comparisons.** `faithful_crystal/physics.py:131-149`. Unit-sphere chordal residuals are bounded by 2, so Huber weights have a structural lower bound of $\delta/2$ for the registered grid. Report the corresponding Tukey suppression diagnostic alongside Huber to distinguish redescending rejection from persistent bond memory.

##### Technical verification receipts

| Check | Result |
|---|---|
| Lean kernel and saved receipt, normal and optimized Python | PASS, 33/33 declarations, zero `sorry`, allowlisted axioms only |
| Python unit tests, `-B` and `-B -O` | PASS, 8/8 in both modes |
| Independent live, Huber and Tukey directional derivatives | PASS, maximum discrepancy $1.68\times10^{-8}$ |
| Independent GL16 maintenance quadrature | PASS, maximum discrepancy $4.45\times10^{-16}$ |
| Production split construction, permutations, held edges, composition orders and betrayal masks | PASS, all 184 distinct seeds |
| Matched intervention, restoration, kick and separate refinement wiring | PASS on inspection and short fixture tests |
| Exact McNemar calculation and Holm step-down implementation | PASS under their respective statistical assumptions |
| Execution lock | Correctly rejected the currently untracked review packet |
| Full confirmatory replay | Inspected only, deliberately unexecuted |

**Final tally: 0 P0, 4 P1, 4 P2 — REVISIONS REQUIRED.**

---

## Author Response & Disposition of Round 1 Findings

Every P1 blocker and every P2 recommendation has been implemented directly in code, protocol, and regression tests:

1. **P1-1 (Conditional InfoNCE penalty scope & exact cluster bounds):** Updated `PROTOCOL.md` §1 and `faithful_crystal_proof/README.md` to restrict the Lean certification strictly to the conditional **InfoNCE self-distinguishability penalty gap** (`infoncePotential`), explicitly list worst-case $m=2$ bounds ($4.80$ for $A_4$, $5.28$ for $\mathbb{Z}_{15}$, $5.99$ for $\mathbb{Z}_{21}$, $6.27$ for $S_4$) alongside natural quotient cluster bounds ($m=3$: $3.89$, $4.61$), and frame total Free Coherence Capital dominance and single-pair shadow avoidance explicitly as empirical hypotheses.
2. **P1-2 (Corrupted-world shadow indicator using `true_obs_align`):** Updated `score.py` (`score_ring_batch` and `score_group_batch`) and `PROTOCOL.md` §3 so the primary shadow indicator uses post-hoc true-observed-edge alignment (`is_shadow = (max_offdiag_cos > 0.90) & (true_obs_align > 0.98)`, using `~betrayed_mask` on post-shock worlds and `is_true == 1` on corrupted worlds; truth masks never enter any simulator), while preserving all-edge `obs_align` and `is_shadow_all_obs` as secondary diagnostics. Added exact `A_4 -> Z_3` cyclic quotient and `S_4 -> Z_2` sign quotient regression tests in `test_faithful_crystal.py`.
3. **P1-3 (Approximate bootstrap classification, skewed-null calibration & consistent mean-null estimand):** Reclassified the primary stratified studentized null-centered paired bootstrap explicitly as **approximate asymptotic mean-null inference** (paired with exact finite-sample two-sided McNemar for binary shadow flips and step-down Holm–Bonferroni), removed the sign-test zero-variance estimand switch completely (using exact two-sided finite-sample bounded-mean e-values on explicit natural bounds `bound` when `obs_se <= 1e-15`, and conservative `p_raw = 1.0` for unbounded zero-variance ratios), added companion exact finite-sample bounded-mean e-value diagnostics (`p_exact_mean_diag`) on every bounded test, and documented + tested Monte Carlo calibration under symmetric, opposing-stratum-mean, skewed `Exp(1)-1`, and discrete `80/20` nulls.
4. **P1-4 (Consistent monotone regularized IRLS Procrustes baseline):** Rewrote `baselines.run_alt_procrustes` to optimize ONE single explicit regularized objective $J_{\mathrm{IRLS}}(Q, R) = -\sum_{a,e} \rho_\delta(\|q_v - R_a q_u\|_2) - \frac{\gamma_1}{2}\|\sum_i q_i\|^2 - \frac{\gamma_2}{4N}\|Q^\top Q\|_F^2$ via exact MM weighted $SO(D)$ Procrustes updates, damped tangent Riemannian ascent on $S^{D-1}$ with strict monotone backtracking acceptance, best-iterate tracking, and a 3-pass final Procrustes operator + IRLS weight refit. Added monotone-ascent & final-refit regression test on nonproduction `S_4` seed `98031` (Huber `delta=0.8` and Tukey `delta=1.1`).
5. **P2-1 through P2-4:** Documented exact $\gamma_{2,\text{Lean}} = \gamma_2/N$ and maintenance integral base (`1` vs `0`) offset; narrowed $S_4$ relation description to partial relation fidelity and noted the $SO(2)$ dimension change; aligned `eval_b_shock_f19` `frac_obs = 0.84`, added `max_cos_sep_vs_live_nematic` to Gate 3 secondary diagnostics, and added pre-shock betrayed bond strength diagnostics (`pre_shock_betrayed_K_mean`, `pre_shock_betrayed_K_min`); qualified Huber's $\delta/2$ residual-weight floor and added Tukey suppression & fidelity secondary diagnostics in Gates 3 and 5.

---

## Round 2 — Cold-Start Verification Review (`gpt-6.3-astra`, `reasoningEffort: xhigh`)

- **Reviewed bundle SHA-256 (13 files including `REVIEW.md`):** `8b3ea0d0051a4c01f077da29f8e772f32d6098c2d860bf0cb5e4010e1af6fcd6`
- **Lean source SHA-256:** `24c60a078af967e20ff511dcf3daddd7fa2a22730b89ca684cbc41b1c88d1c60`
- **Foundation pin:** `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`
- **Verdict:** **READY TO LOCK AND RUN** (`0 P0, 0 P1, 4 P2`)

### Verbatim Review Report (repo-relative path links)

#### Story Emerging from the Review

**READY TO LOCK AND RUN.** The repairs address the scientific problems identified in the first review. The revised scoring now detects collapsed representations even when the system correctly rejects false observations, and the classical competitor consistently improves the objective it was designed to optimize. The statistical procedure now acknowledges where its evidence is approximate, with an independent conservative check for bounded measurements. The remaining issues concern reporting precision and interpretation, and none warrants delaying the experiment.

#### Technical Details & Receipts

**Round 2 verdict — 0 P0, 0 P1, 4 P2.** All original blockers are resolved.

Citations below are relative to `platonic-manifolds/experiments/geometry_of_number/`, using the `faithful_crystal/` and `faithful_crystal_proof/` directories.

##### Round 1 verification checklist

| Finding | Disposition | Independent verification |
|---|---|---|
| P1-1 — InfoNCE penalty scope | **PASS** | The revised protocol and proof README correctly restrict certification to the conditional penalty gap. Recomputed all six temperature thresholds. `faithful_crystal/PROTOCOL.md:27`, `faithful_crystal_proof/README.md:10`, `faithful_crystal_proof/FaithfulCrystal.lean:327-341` |
| P1-2 — Corrupted-world shadow detection | **PASS** | Both scoring paths correctly exclude false observations from the primary alignment statistic. The original nonproduction Nematic failure reproduces and is now detected. No truth-mask dependence enters the dynamics. `faithful_crystal/score.py:191-208`, `faithful_crystal/score.py:295-311`, `faithful_crystal/run.py:334-372` |
| P1-3 — Statistical inference | **PASS** | Reproduced all five documented calibration rates exactly. Verified the bounded-mean e-value derivation and numerical implementation, consistent zero-variance estimand, warning-free degenerate resampling, natural bounds and Holm correction. `faithful_crystal/PROTOCOL.md:61-66`, `faithful_crystal/score.py:335-537` |
| P1-4 — Regularized IRLS Procrustes | **PASS** | The objective, tangent gradient, weighted rotation updates, backtracking, restart selection and final weight recomputation are consistent. Dev and evaluation share the repaired implementation. `faithful_crystal/baselines.py:31-202`, `faithful_crystal/baselines.py:269-291`, `faithful_crystal/run.py:424-429` |
| P2-1 — Lean parameter mapping | **PASS** | Confirmed `γ₂_Lean = γ₂_Python/N` and maintenance reference bases of 1 and 0 respectively. The additive offset preserves derivatives and within-world rankings. `faithful_crystal/PROTOCOL.md:15`, `faithful_crystal_proof/FaithfulCrystal.lean:539-556`, `faithful_crystal/physics.py:163-180` |
| P2-2 — Partial group relations | **PASS** | The protocol correctly qualifies the three power relations and identifies the dimensional confound of the commuting control. Independently confirmed the additional cube relation on the actual generated tables. `faithful_crystal/PROTOCOL.md:59`, `faithful_crystal/score.py:287-293` |
| P2-3 — Protocol parity | **PASS** | F19 shock uses `0.84`. Gate 3 includes the paired maximum-cosine comparison. Gate 4 records selected and unselected pre-shock bond strengths, with raw strengths recoverable from the archived state and masks. `faithful_crystal/world.py:287`, `faithful_crystal/score.py:678`, `faithful_crystal/run.py:298-306` |
| P2-4 — Huber suppression qualification | **PASS** | Verified the `δ/2` weight floor for all registered Huber flow settings and Tukey's zero-weight cutoff. Both required gates report the Tukey fidelity and suppression diagnostics. `faithful_crystal/physics.py:131-149`, `faithful_crystal/score.py:679-680`, `faithful_crystal/score.py:791-792` |

##### Remaining findings

**P0 — None.**

**P1 — None.**

**P2 — Four non-blocking notes.**

1. **Residual total-capital wording.** The unchanged Lean docstring still infers higher total capital from equal edge alignment. The theorem statement correctly proves only the penalty inequality. Separately, the revised protocol says Gates 2 and 5 test total-capital dominance, although their actual endpoints concern accuracy, separation, collapse and fidelity. Keep total-capital ordering an open hypothesis without claiming those gates directly establish it. The formal proof itself is sound. `faithful_crystal_proof/FaithfulCrystal.lean:321-334`, `faithful_crystal/PROTOCOL.md:27`.
2. **Zero-variance standard-error reporting.** The bounded fallback returns an unstratified standard error under the field `se_stratified`. For two constant strata containing sixteen ones and sixteen zeros, the genuine stratified standard error is zero, while the returned field is `0.0898026510`. The e-value, mean difference and gate verdict remain correct. Returning the already computed `obs_se` would resolve this reporting discrepancy. `faithful_crystal/score.py:357`, `faithful_crystal/score.py:432-467`.
3. **Exact McNemar scope.** The binomial calculation is correct under discordant-pair sign symmetry. With fixed heterogeneous strata, equality of the pooled mean alone does not establish that conditional symmetry. State the binary test's assumption explicitly and restrict the promise of `p_exact_mean_diag` to bounded bootstrap comparisons, since McNemar outputs omit it. `faithful_crystal/PROTOCOL.md:61-65`, `faithful_crystal/score.py:382-401`.
4. **IRLS final-refit precision and regression description.** The archived response describes both regression modes at `δ=0.8`, while the actual test uses Huber `0.8` and Tukey `1.1`. Both pass, and I independently checked Tukey `0.8` successfully. The three final refits are a finite optimization budget. On nonproduction S4 seed `98031`, Tukey `δ=1.5`, tag `741`, five restarts and sixty iterations, one further refit improved the objective by `1.85×10⁻⁶`. This is small and consistent with the registered algorithm. Avoid claiming universal final stationarity. `faithful_crystal/REVIEW.md:126`, `faithful_crystal/test_faithful_crystal.py:239-263`, `faithful_crystal/baselines.py:165-185`.

##### Independent verification receipts

- **Formal verification — PROVEN (Lean 4):** Normal and optimized checker executions both passed `33/33` declarations, zero `sorry`, allowlisted axioms only, with exact saved-receipt agreement (`9cc45d6908cbe4944e436631ac2f9acaf7e82a65`, Lean source SHA-256 `24c60a078af967e20ff511dcf3daddd7fa2a22730b89ca684cbc41b1c88d1c60`). Recomputed inverse-temperature thresholds for `m=2`: `4.795791`, `5.278115`, `5.991465`, `6.270988`; for `m=3`: `3.891820`, `4.605170` (all `< 8.0`).
- **Numerical checks:** `-B -W error` PASS 9/9; `-B -O -W error` PASS 9/9; 184 distinct production seeds; corrupted A4/S4 quotient regression PASS; original A4 Nematic fixture (`98031..98038`, 400 steps) primary detects 7/8 vs all-edge 0/8; independent alignment recomputation max diff `1.11e-16`; independent IRLS tangent FD max diff `5.13e-9`; 60/60 IRLS restart traces monotone; independent direct-product e-value max rel diff `2.00e-15`; zero warnings on degenerate resamples; all 5 bootstrap calibration rates reproduced verbatim (`0.0050, 0.0050, 0.0000, 0.0275, 0.0175`).

**Final tally — 0 P0, 0 P1, 4 P2. READY TO LOCK AND RUN.**

---

## Pre-Lock Disposition of Round 2 P2 Notes

Prior to establishing the clean execution pin (`PIN`), the three non-blocking reporting cleanups were applied directly without altering Lean proofs (`FaithfulCrystal.lean`) or live physics (`physics.py`):
1. **R2 P2-1:** Updated `PROTOCOL.md` §1 so total-capital ordering is kept strictly as an open hypothesis rather than claimed as a direct endpoint of Gates 2 and 5 (the unchanged Lean docstring in `FaithfulCrystal.lean:321-334` is preserved verbatim so the audited Lean SHA-256 remains invariant; only the theorem statement's penalty inequality is cited).
2. **R2 P2-2:** Set `ev["se_stratified"] = float(obs_se)` in `score.py` on the bounded zero-variance branch so stratified SE is reported consistently as `0.0` even across constant differing strata.
3. **R2 P2-3 & P2-4:** Clarified McNemar's discordant-pair sign-symmetry assumption and restricted `p_exact_mean_diag` strictly to bounded bootstrap comparisons in `PROTOCOL.md` §3; corrected the R1 response note above to specify Huber `delta=0.8` and Tukey `delta=1.1` and 3-pass finite final refit budget.

