# M3D-17 Pre-Run Adversarial Review — Round 1 (Astra, Cold-Start)

**Reviewer:** Astra (`gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only)  
**Date:** 17 December 2026  
**Verdict:** **PASS (0 P0 · 0 P1 · 4 P2)** — Evidence ceiling: `PRELIMINARY / EXPLORATORY`

## Story Emerging from the Review

The study is ready to test whether a molecule’s actual shape adds useful information beyond its bond diagram, and whether evolving interactions between individual atoms make that information more useful.

The scientific design passed review. The new readout preserves information that the earlier logarithm discarded, the living dynamics behaved consistently throughout the pilot, and the controls isolate the proposed mechanisms. I found minor reporting and verification gaps that leave the primary decisions unaffected.

I recommend proceeding to the implementation lock and execution without another adversarial review round.

## Technical Details & Receipts

**R1 VERDICT — PASS**  
**0 P0 · 0 P1 · 4 P2**  
**Evidence ceiling — PRELIMINARY / EXPLORATORY**

### Non-blocking findings (All 4 polished prior to pre-run lock commit)

| ID | Finding | Recommended correction | Disposition |
|---|---|---|---|
| P2-1 | Strict Qwen win/loss/tie counts include all molecules, although the effect, interval and p-value correctly use strict weights. Reproduced synthetically. (`schur3d_summary.py:153-169`, `living3d_summary.py:69-72`) | Count only positive-weight rows for strict contrasts. Expected total is 498 draw-level outcomes. | **Applied** in `schur3d_summary.py` (`pos = wt > 0.0`). |
| P2-2 | M3D-16 legacy parity checks aggregate metrics within `1e-12`. The protocol requests exact parity. Archived feature matrices and nuisance covariates are identical, and the transfer path matches. (`schur3d_run.py:81-92`) | Compare archived per-split class votes and Top-10 decisions directly when recording. | **Applied** in `schur3d_run.py` (`check_m3d16_legacy_parity` checks per-split exact class & Top-10 parity plus aggregate parity). |
| P2-3 | The legacy Debye guard allows `1e-10` on floored log-density and D2, while the protocol specifies `1e-13` on raw power and D2. All independently checked rows satisfy the tighter bound. (`schur3d_physics.py:227-233`) | Check raw power against the adapter and D2 against the archive at the stated tolerance. | **Applied** in `schur3d_physics.py` (`< 1e-13` on raw power & D2, `< 1e-12` on D1_log). |
| P2-4 | The far-distance diagnostics use `>= 6 Å`, while the protocol says `> 6 Å`. (`schur3d_physics.py:172-190`) | Use the strict boundary and include exact equality in the preceding bin. | **Applied** in `schur3d_physics.py` (`> 6.0` and `4.0 <= d <= 6.0`). |

### Verified checks

| Check | Outcome | Evidence |
|---|---|---|
| Lean compilation | PASS | Lean `4.31.0-rc1`, `-DwarningAsError=true`, exit 0, zero warnings and zero `sorry`. |
| Signed-log theorem | PASS | Positive argument, exact arsinh identity, strict monotonicity and error bound (`lean/SchurBridge.lean:97-142`). |
| Coherence PSD | PASS | Arbitrary real coefficient quadratic form reduced to sums of squares (`lean/SchurBridge.lean:155-193`). |
| Centered Schur Gram | PASS | Genuine tensor realization and reference-centered PSD proof (`lean/SchurBridge.lean:195-241, 318-408`). |
| Consensus decomposition | PASS | Exact decomposition, Cauchy–Schwarz bound and uniform-weight cancellation (`lean/SchurBridge.lean:424-465`). |
| Spatial physics | PASS | Correct `Z^-2` scale, screened energy, full-matrix Debye contractions and preserved negative bins (`schur3d_physics.py:56-88`). |
| Coherence controls | PASS | Mean matching, tie averaging, symmetry, rigid-transform invariance and exhaustive 720 permutations for each of three synthetic tie patterns (`schur3d_physics.py:91-135`). |
| Yukawa and diagnostics | PASS with P2-4 | Independent coupling reconstruction error `1.11e-16`. Covariance decomposition and bound reproduced (`schur3d_physics.py:138-209`). |
| Anti-leakage | PASS | All 15 archived splits verified. One shared bath, reference-only residualization and cyclic sham, unchanged queries, reference-only KPCA and rotation (`schur3d_transfer.py:25-120`). |
| Native scoring | PASS | Synthetic explicit tensor PCA agreement within `2.97e-15`, full native cosine agreement within `1.95e-16`. |
| Statistical decisions | PASS | Correct 3/8 comparator sets, intersection-union maximum, Holm-4 adjustment, positive-effect and lower-bound requirements. |
| Strict bootstrap | PASS with P2-1 | 166 molecules across 123 represented groups. All 4,000 bootstrap denominators positive, minimum `0.644578`. |
| HTML summary | PASS | Synthetic rendering succeeded. Correct primary endpoints, gate verdicts, exploratory tier and scaffold qualification (`schur3d_view.py:59-99`). |

All four headline Lean theorems depend exclusively on `[propext, Classical.choice, Quot.sound]`. No vacuous hypotheses or trivialized conclusions were found.

### Independent outcome-blind pilot

| Diagnostic | Gaussian | Yukawa |
|---|---:|---:|
| Monotone trajectories | 10/10 | 10/10 |
| Minimum capital increment | +0.371272 | +0.279866 |
| Maximum coupling difference, 48 vs 96 steps | 4.94543e-4 | 5.19661e-4 |
| Maximum alignment difference, 48 vs 96 steps | 1.16820e-4 | 1.37548e-4 |

All 21 molecular arms were finite throughout the pilot. Maximum uniform Debye raw-power discrepancy was `1.11e-16`. Maximum D2 discrepancy was `9.10e-15`.

| Graph row | Raw power at bin 20 | Legacy log | Signed continuation |
|---|---:|---:|---:|
| 795 | +2.04455e-7 | -15.402918 | -10.602480 |
| 917 | -2.00742e-4 | -27.631021 | -13.657381 |

### Execution and provenance

- **Preregistration:** `3499e71daee0deb328be5e48db2e95069ccde7a1`
- **Audited leaf HEAD:** `5fd6a65c11e3270fcfc42cedf9f211228091fae6`
- **Input verification:** All 60 manifest entries covering 57 distinct tracked paths passed SHA-256 verification. Zero absolute workstation paths.
- **Unit tests:** Single-threaded BLAS, RDKit `2025.09.1`. Both `-B` and `-B -O` passed 5/5 tests.
- **Protocol SHA-256:** `9b67035964679b1179466c47cc9213481bcaf27bd8e19d50b20383d31829b9b8`
- **Input-lock SHA-256:** `4f55f944679af19811238840d5a0aa5303fecad6d26f1b46213e432f90c88c0d`
- **Lean SHA-256:** `e1e8d1358f9546e0a22994b2232d7839eee5eaffd122fa8eddf35008e2e53031`
