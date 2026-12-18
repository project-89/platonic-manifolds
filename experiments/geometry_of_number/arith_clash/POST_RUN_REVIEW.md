# R-X9 Independent Post-Run Adversarial Audit (`POST_RUN_REVIEW.md`)

- **Auditor:** Fresh cold-start read-only `gpt-6.3-astra` (`reasoningEffort: xhigh`, independent from author session)
- **Audit Thread:** `thread:delegated-task:command%3Amcp%3A7dfb1200-1a8c-4851-95cd-bd4e053c3af0%3Adelegate-task%3Arx9-postrun-audit`
- **Audited Source Pin:** `58f047e87d1ca597741a89c04e088c2f4c75cad1`
- **Audited Raw Archive Commit:** `d9edc9a05417847f9bc2b5d9d949a4df6577e321`
- **Audited Foundation Pin:** `8ba896d6a1a05bea18e46e680930f38a9d06ddd2`
- **Preservation Note:** Archived verbatim below; absolute local workstation links were normalized strictly to repository-relative paths to prevent local-path leaks.

---

## Conceptual Assessment

**VERIFIED WITH CAVEATS**

The experiment asked whether a living lattice could discover how addition and multiplication fit together, learn which observations to trust, and uncover the hidden structure of composite numbers.

The result is mixed, and the recorded experimental failure is correct. The lattice genuinely learned useful relationships. Moving its learned bond strengths onto the wrong connections severely damaged its predictions, even though the overall distribution of strengths remained unchanged. That is persuasive evidence that the locations of those bonds carry useful information.

The more ambitious claims remain unresolved. A competing method sometimes recovered the arithmetic just as well, and the composite-number experiment repeatedly settled into simpler arrangements that explained the observations while losing important distinctions between numbers.

The most useful next experiment would investigate why the lattice sometimes selects those incomplete arrangements. The evidence suggests that finding a good geometric solution and recognizing which solution will predict missing information are separate challenges.

## Technical Details & Receipts

**Audit disposition:** `VERIFIED WITH CAVEATS`  
**Confirmatory verdict:** `FAIL — 4/6 gates passed`  
**Scientific blockers discovered:** None that invalidate the recorded verdict.

### 1. Git custody and locked verification

| Check | Independent result |
|---|---|
| Pre-run source PIN | PASS — `58f047e87d1ca597741a89c04e088c2f4c75cad1` |
| Detached worktree | PASS — clean, correct HEAD |
| Archive commit | PASS — `d9edc9a05417847f9bc2b5d9d949a4df6577e321` |
| Source PIN ancestor of archive | PASS |
| Locked source and proof inventory | PASS — 13/13 SHA-256 digests |
| Committed archive inventory | PASS — 70/70 files matched Git blobs byte-for-byte |
| Individual manifest entries | PASS — 68/68 |
| Foundation HEAD | PASS — `8ba896d6a1a05bea18e46e680930f38a9d06ddd2` |
| Mathlib checkout | PASS — `d568c8c09630de097a046763c17b9ea99f95f950` |
| Split integrity | PASS — 144 worlds, 352 operator channels, 4,384 observed edges |

The archive contains **65 NPZ files, four JSON files and one SHA-256 manifest**. The archive commit subject incorrectly says 67 NPZ outputs. The actual committed inventory matches the audit brief.

The archive and experiment source scopes were clean. The main working checkout and Foundation contain unrelated pre-existing changes outside the audited scopes.

#### Executed verification matrix

I used the matching Python 3.11.7, NumPy 2.4.6 and SciPy 1.17.1 environment with all requested single-thread and bytecode settings.

| Executed check | `-B` | `-B -O` |
|---|---:|---:|
| Locked `--check` | PASS | PASS |
| Lean kernel and receipt verification | 39/39 PASS | 39/39 PASS |
| Unit and regression suite | 10/10 PASS | 10/10 PASS |

All six executions returned exit code zero.

### 2. Formal proof audit

**Evidence tier — PROVEN (Lean 4), under stated premises.**

I inspected the theorem statements and independently executed the [proof checker](../arith_clash_proof/check.py) against the pinned Foundation checkout.

The [formal packet](../arith_clash_proof/ArithClash.lean) establishes the claimed conditional algebraic obstruction, multiplier uniqueness, constructive witness, determinant lifting, Cayley orthogonality, continuous three-sector capital derivative and CLR threshold.

- Zero `sorry` declarations.
- Dependencies restricted to the standard axiom allowlist.
- Verified Lean toolchain `v4.31.0-rc1`.
- Exact agreement with the committed proof receipt.

The continuous ascent theorem applies to differentiable trajectories satisfying its specified dynamics and positivity assumptions. Discrete RK2 monotonicity, numerical convergence, empirical arithmetic recovery and universal dimensional minimality remain separate questions.

### 3. Independent physics reconstruction

I implemented the entire three-sector flow independently in memory, without importing `physics.py`. The reconstruction used direct indexed edge accumulation, a Gram-matrix formulation of the site regularizer, independently evaluated Bessel functions, 32-point quadrature and an algebraically equivalent Cayley solve.

I replayed all eleven restarts across three confirmatory worlds. I also integrated each selected trajectory over its entire physical horizon using SciPy DOP853 with `rtol=2e-12` and `atol=2e-14`.

#### Independent RK2 versus archived endpoints

| World 0 | Maximum \|\Delta Q\| | Maximum \|\Delta R\| | Maximum \|\Delta K\| | Minimum \Delta F across restarts |
|---|---:|---:|---:|---:|
| F₁₃, SO(6) | 8.44e−14 | 8.94e−14 | 6.33e−14 | 7.2713e−6 |
| Z₁₅, SO(6) | 2.95e−13 | 3.28e−13 | 9.15e−14 | 5.1603e−6 |
| F₇, SO(7) | 1.14e−13 | 2.66e−13 | 2.95e−14 | 3.9755e−6 |

All three independently selected winning restarts matched the archive.

Across the reconstructed RK2 trajectories, the maximum orthogonality error was `1.20e−13`, maximum determinant error `9.39e−14`, and maximum unit-norm error `3.33e−16`. Every independently reconstructed capital increment was positive.

#### Independent continuous-time comparison

| World | Horizon | Maximum trajectory error, dt=.04 | Maximum trajectory error, dt=.02 | Error reduction |
|---|---:|---:|---:|---:|
| F₁₃ | 120 | 1.2093e−3 | 2.7388e−4 | 4.42× |
| Z₁₅ | 100 | 6.9725e−4 | 1.6539e−4 | 4.22× |
| F₇ | 100 | 2.4293e−3 | 6.4362e−4 | 3.77× |

The convergence ratios support second-order integration. DOP853 independently exhibited positive sampled capital increments throughout all three trajectories.

I also reconstructed capital using 40-point quadrature at **1,124 archived endpoints and intervention snapshots**. Maximum discrepancy was `4.09e−14`.

#### Archive-wide physical diagnostics

| Gate 1 quantity | Result | Required |
|---|---:|---:|
| Minimum monitored capital increment | 1.99012e−6 | ≥ −1e−7 |
| Maximum telescoping discrepancy | 3.48166e−13 | < 1e−10 |
| Maximum orthogonality error | 2.01061e−13 | < 1e−12 |
| Maximum determinant error | 3.17968e−13 | < 1e−12 |
| Maximum unit-norm error | 3.33067e−16 | < 1e−12 |
| Mean refinement accuracy change | 0 | ≤ .02 |
| Mean refinement alignment change | 5.60558e−6 | ≤ .01 |
| Mean refinement commutator change | 2.57767e−6 | ≤ .05 |

The archived monitoring summaries cover 972 confirmatory trajectories. The NPZ files retain selected final states and diagnostic summaries rather than complete step-by-step trajectories. My full independent trajectory reconstruction therefore covers the sampled worlds described above.

### 4. Intervention custody

Direct literal dtype, shape and contiguous-byte comparisons established:

| Identity | Result |
|---|---|
| `restored_k == live` on Q, R, K, W, selected restart, starting and final capital, all restart objectives | 60/60 PASS |
| Shared fork Q, R, K, F, restart and all pre-intervention objectives | 60/60 PASS |
| Preserved final K equals intervention K | 60/60 PASS |
| Per-operator sorted K identity | 120/120 PASS |
| Scramble genuinely changes bond locations | 120/120 PASS |
| Independently regenerated scramble permutation | 120/120 PASS |

The restoration files differ in monitoring fields because the restoration arm does not collect the same capital diagnostics. The required physical state identity is literal.

The pre-intervention selector chose a different restart from ordinary final-objective `live` in **12/60 worlds**. This confirms the importance of using `live_fork` for matched causal inference.

### 5. Independent metrics and statistical reconstruction

I implemented scoring independently from the raw NPZ arrays, without importing `score.py`, including both composition orders, transition-table scoring, nearest-neighbor arithmetic, gauge conjugation, rank-based AUROC, bond-weight ratios and residue contrasts.

I independently reconstructed the registered bootstrap sampling streams, studentization, bounded-mean e-values, exact McNemar probabilities and step-down Holm adjustments.

| Recalculation | Agreement with committed report |
|---|---:|
| Aggregate metric entries | 734/734 |
| Maximum aggregate discrepancy | 8.88e−16 |
| Primary hypothesis tests | 33/33 |
| Maximum effect discrepancy | 1.11e−16 |
| Maximum raw or Holm p-value discrepancy | 2.17e−19 |
| Secondary Gate 3 diagnostics | 3/3 |
| Gate verdicts | 6/6 |

#### Independent gate verdicts

| Gate | Result | Decisive finding |
|---|---|---|
| 1. Physics and custody | **PASS** | All numerical, restoration, fork and refinement conditions met |
| 2. Corrupted prime fields | **PASS** | All 11 registered controls beaten |
| 3. Memoryless rivals | **FAIL** | Tukey accuracy comparison misses significance |
| 4. Causal bond memory | **PASS** | Preserved placement substantially outperforms scrambling |
| 5. Composite and prime dimensionality | **FAIL** | Accuracy floor missed and six significance conditions fail |
| 6. Anonymous multipliers | **PASS** | All six primary comparisons pass, exact recovery 32/32 |

#### Gates 2–4 primary comparisons

Positive effects favor the registered hypothesis. Lower-is-better metrics use reversed differences.

| Gate | Comparison | Mean advantage | Raw p | Holm p |
|---|---|---:|---:|---:|
| 2 | Transition table | .733584 | .000010 | .000110 |
| 2 | Spectral Procrustes | .847841 | .000010 | .000110 |
| 2 | Fixed alternating Procrustes | .538462 | .000010 | .000110 |
| 2 | Huber IRLS | .319163 | .000010 | .000110 |
| 2 | Tukey IRLS | .425727 | .000010 | .000110 |
| 2 | Frozen K | .398478 | .000010 | .000110 |
| 2 | Ungated CLR | .300555 | .000010 | .000110 |
| 2 | Flat living | .918980 | .000010 | .000110 |
| 2 | Abelian SO(2) | .874798 | .000010 | .000110 |
| 2 | Frozen R | .818069 | .000010 | .000110 |
| 2 | Frozen Q | .886389 | .000010 | .000110 |
| 3 | Accuracy versus Tukey | .092574 | .010790 | **.010790** |
| 3 | Closure error versus Huber | .414192 | .002780 | .005560 |
| 3 | Lie-weight suppression versus Huber | .183915 | .000100 | .000300 |
| 4 | Preserved versus scrambled accuracy | .579963 | .000010 | .000030 |
| 4 | Preserved versus scrambled closure | 2.212164 | .000010 | .000030 |
| 4 | Live fork versus scrambled accuracy | .599299 | .000010 | .000030 |

Additional thresholds independently reproduced:

- Live arithmetic accuracy `0.966007`.
- Live exact multiplier recovery `0.95`, Abelian recovery `0`.
- Live bond AUROC `0.988550`.
- Live lie-to-true weight ratio `0.047618`.
- Preserved, scrambled and live-fork accuracies `0.948133`, `0.368170` and `0.967469`, respectively.

#### Gate 5 primary comparisons

| Comparison | Mean advantage | Raw p | Holm p |
|---|---:|---:|---:|
| SO(3) composite alignment | .115748 | .000650 | .004550 |
| SO(3) mod-3 contrast | .751710 | .002270 | **.013620** |
| SO(6) composite accuracy | .153472 | .134849 | **.267797** |
| SO(6) composite alignment | .036904 | .000010 | .000100 |
| SO(6) composite closure | .781516 | .009150 | **.036600** |
| SO(6) mod-3 contrast | .120251 | .133899 | **.267797** |
| SO(6) mod-5 contrast | .563347 | .011950 | **.036600** |
| F₁₇ SO(9) accuracy improvement | .395833 | .000010 | .000100 |
| F₁₇ SO(9) alignment improvement | .042252 | .000020 | .000160 |
| F₁₇ SO(9) closure improvement | 1.340887 | .002560 | **.013620** |

Z₁₅ SO(6) accuracy was `0.757639`, below the registered `0.80` floor. F₁₇ improved from `0.604167` at SO(6) to `1.0` at SO(9).

#### Gate 6 primary comparisons

| Comparison | Mean advantage | Raw p | Holm p |
|---|---:|---:|---:|
| SO(6) ×2 versus ×3/×5 | .812500 | 5.756e−8 | 2.878e−7 |
| SO(7) versus SO(6) accuracy | .280258 | .001076 | .001076 |
| SO(7) versus SO(6) held multiplication | .541667 | 5.769e−6 | 1.731e−5 |
| SO(7) versus SO(6) closure | 1.977889 | 1.000e−5 | 2.000e−5 |
| SO(7) versus SO(2) accuracy | .673611 | 3.152e−7 | 1.261e−6 |
| SO(7) versus SO(2) exact recovery | 1.000000 | 4.657e−10 | 2.794e−9 |

Exact anonymous multiplier recovery was `0/32` at SO(2), `26/32` at SO(6), and `32/32` at SO(7).

### 6. Mechanistic findings and required caveats

#### Gate 3 — The Tukey miss is genuine

The registered comparison produces `1,078` bootstrap exceedances in `100,000` draws.

$$
p_{\rm raw}=p_{\rm Holm}=\frac{1079}{100001}=0.0107898921011.
$$

The miss occurs before multiplicity correction. The comparison is sensitive to two substantial reversals in F₁₉ worlds 0 and 9, with accuracy differences of `−0.739766` and `−0.713450`.

I independently replayed all five live and Tukey restarts in both reversal worlds and F₁₃ world 29. Selected endpoints agreed with the archive within `8.1e−13`.

The additional replay exposed a meaningful selection effect. In F₁₃ world 29, Tukey found a perfect arithmetic solution in restart 3, but its own unsupervised objective selected restart 1 with accuracy `0.153846`. This supports investigating objective selection alongside early bond suppression.

Huber also deserves equal reporting. Its arithmetic accuracy was `0.975390`, versus live `0.966007`, with secondary paired `p=0.707353`. Live achieved stronger closure fidelity and lower false-edge weights. General arithmetic superiority over robust memoryless flows remains unestablished.

#### Gate 5 — Independent confirmation of the three solution families

**Evidence tier — PRELIMINARY / EXPLORATORY.**

I independently decomposed the selected site configurations into modular Fourier components and compared their Gram matrices against ideal residue representations.

| Observed solution family | World IDs | Count | Mean accuracy | Mean effective dimension |
|---|---|---:|---:|---:|
| CRT direct sum | 0, 1, 3, 4, 6, 7, 11, 13, 14, 15 | 10 | 1.000000 | 6.000 |
| Mod-5 quotient | 2, 8, 9 | 3 | .162963 | 4.000 |
| Frustrated six-dimensional configuration | 5, 10, 12 | 3 | .544444 | 5.882 |

The ten CRT solutions match the ideal direct-sum Gram matrix within `1.45e−13`, with one-third of Fourier energy in the order-3 sector and two-thirds in the order-5 sector.

The three quotient solutions concentrate at least `99.99957%` of their Fourier energy in the order-5 sector. World 8 has a maximum ideal-Gram discrepancy of `2.31e−5`. **Describe this group as three mod-5 or near-mod-5 solutions**, reserving exact language for the appropriate mathematical construction.

The remaining configurations concentrate `96.01–96.67%` of Fourier energy in primitive order-15 modes. Their residue contrasts are negative for both factors.

These are well-separated empirical endpoint families. Establishing their actual attraction basins, stability or universal accessibility requires additional analysis.

#### Gate 6 — Strong geometric evidence with a bounded interpretation

SO(6) held multiplication accuracy was `1.0` for ×2 and `0.1875` for each of ×3 and ×5.

An independent singular-vector analysis of SO(7) found that the leading six-dimensional site subspace carried positive orientation for ×2 and negative orientation for both ×3 and ×5 in every world. The complementary direction supplied the compensating orientation reversal.

This supports the determinant-lifting interpretation. The experiment establishes exact recovery of the tested anonymous multiplier identities. Their numerical ordering follows from those decoded identities. It does not independently establish a general mechanism for discovering primality or ordering arbitrary primes.

#### Further interpretation boundaries

- **Capital and capability remain distinct.** All reconstructed live trajectories climbed capital, including trajectories that recovered arithmetic poorly.
- **Bond memory is causally supported.** The matched intervention establishes that learned edge placement matters. It does not independently isolate every proposed aspect of continuous inertia.
- **Composition generalization is qualified.** Of 1,920 Split A composition queries, 1,372 had both constituent transitions observed. The composed operation was withheld, while many component facts were available.
- **Bootstrap inference remains approximate.** The registered studentized bootstrap is reproducible. Its small-sample behavior merits caution, especially for the heterogeneous composite results. Gate 6's bounded-mean and McNemar tests have their specified finite-sample guarantees.
- **The implementation has a numerical bond floor.** Some SO(2) and ablated trajectories reach it. The exact continuous CLR theorem applies to the underlying positive-bond flow, while the implemented floor is a numerical modification.
- **Verification scope.** I executed both locked `--check` modes and the requested independent reconstructions. I did not execute the complete production `--replay` across all 65 NPZ archives. The committed [report](../../../results/geometry_of_number/arith_clash/run/report.json) retains its original `PRELIMINARY / EXPLORATORY` tier.

### 7. SHA-256 receipts

| Artifact | Verified SHA-256 |
|---|---|
| Pre-run source bundle | `575ea19c5b62072f6cab7b829525db567700c46062715736f99b1b6e72fdc5a5` |
| [receipts.sha256](../../../results/geometry_of_number/arith_clash/run/receipts.sha256) | `6d8863a059359ec3b9153d289a4ed265c8a21a925b574787033423ce0967a8d5` |
| [report.json](../../../results/geometry_of_number/arith_clash/run/report.json) | `3c37323955f705f0d3d05821d1d5d153716d9a558640c42efa73d705ae703fdc` |
| [lock.json](../../../results/geometry_of_number/arith_clash/run/lock.json) | `0214f520acc5bc7a96584cdf6d4bd08499eb121389fac727bcbb6fef25cc62cd` |
| [dev_selection.json](../../../results/geometry_of_number/arith_clash/run/dev_selection.json) | `9ddfc6f00191c3afe681ac25975829a89b4596ab00143c112618e8df55ed8938` |
| [ArithClash.lean](../arith_clash_proof/ArithClash.lean) | `961af24b2189d5000d6ff72a001d272699a94a95f3fb98b9a2aafa1191a03ae5` |
| [Lean receipt](../arith_clash_proof/receipt.json) | `145ab319a7f9bddce0a5e4df5e8189d0d72f195d2db00d12b3de3a2bd33ad581` |

**Final recommendation:** Accept the archived result as independently reproduced within the audited scope. Preserve the registered `FAIL` verdict and both honest misses. Pursue objective selection and composite solution accessibility in a separately preregistered follow-up.

No repository files were modified and no commits were created.
