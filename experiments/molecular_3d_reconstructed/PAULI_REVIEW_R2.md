# M3D-20 Pre-Run Verification Audit — Round 2 (`PAULI_REVIEW_R2.md`)

**Reviewer:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, cold-start read-only, strictly outcome-blind)  
**Thread Link:** `[Astra R2 Pre-Run Fix Verification of M3D-20 (pauli01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A82ec3e7c-589e-4ac5-b501-3fa3a824667f%3Adelegate-task%3Am3d20-astra-prerun-r2-001)`  
**R2 Verdict:** `GO · 12/12 PASS · 0 P0 · 0 P1 · 0 P2 outstanding`

---

## R2 Verification Summary

| ID | Verdict | Verification Receipt |
|---|---|---|
| **P0-1** | **PASS** | `screened_clr_positive` proves strict positivity from `0 < x 0` alone via first-zero exclusion + Grönwall. Lean compiled with `-DwarningAsError=true`; `0` errors, `0` warnings, `0 sorry`; all `8/8` theorems strictly on `[propext, Classical.choice, Quot.sound]`. |
| **P0-2** | **PASS** | Both original R1 threshold-crossing discrete sign-flip reproducers match exact rational/integer counts (`137/10001` retrieval, `133/10001` macro recall); all 49 previously discarded retrieval ties restored; 7 synthetic cases exact. |
| **P0-3** | **PASS** | `PAULI_PROTOCOL.md` and `pauli_view.py` explicitly state conditional paired-component sign-symmetry requirement for exact C1 inference and approximate inference otherwise. |
| **P1-1** | **PASS** | Local positive `CERT_TOL = 1e-12`, `MAX_BISECT = 8`; stationary, near-stationary, and identical-subkernel systems certify with zero subdivisions; forced exhaustion counts exactly 8 subdivisions. |
| **P1-2** | **PASS** | Synthetic rank-176 sparse bath passes primary `128`-D and records explicit `available: false` with rank/reason at `256`-D; rank-99 primary rejected; reference-only target and spelling ranks are `343` in every locked C3 fold. |
| **P1-3** | **PASS** | Seven manifests cover `84` unique inputs + `16` scaling + `15` fullfield01 parity files = `115/115` verified; all `26` dependencies covered; dirty worktree rejected; `--allow-dirty` and `--skip-part-a` removed from CLI. |
| **P1-4** | **PASS** | Exploratory `evolve_pauli_subkernel_clr` matches fixed-original-drive inverse `(K_T + γ I)^{-1}` to `6.66e-16` (ref) and `2.57e-16` (query); `η = 0.5` and median-drive `r_sub` documented in protocol. |
| **P1-5** | **PASS** | Part A `f0d0` verifies all `1,011` subject names, `203` spelling predictions/language, exact archived parity, and molecule/component-averaged repeated-draw dense-vs-sparse contrasts. |
| **P1-6** | **PASS** | Clean C2 non-withdrawn sensitivity bath independently reconstructed: `178` eligible parents, `10` classes, `0` withdrawn references or queries, `0` group crossings, fold min class counts `7, 9, 5, 7, 8`. |
| **P2-1** | **PASS** | Formal coverage prose aligned with actual theorem premises. |
| **P2-2** | **PASS** | Diagnostics-disabled `pauli_charge_solve` executes strictly 1 Cholesky factorization and 0 eigendecompositions with bit-identical outputs. |
| **P2-3** | **PASS** | `pauli_view.py` displays inference and archived-target disclosures and scales the mixed C1 bar chart across all displayed arms without clipping. |

## Reviewed Pre-Commit Receipts

- **Preregistration Commit (`Commit 1`):** `f3306a6754026d730da01fee5570d58ec64ee846`
- **Foundation HEAD:** `1e82b23b6cea07b101ab90cfcb72ad7429e31b70`
- **Lean Source SHA-256:** `de0f0eb20945b3f8fcf8fc9913edf613ca3552665506292c872a43fdbc14d9a2`
- **Revised Protocol SHA-256:** `f604b2201d7d695c278fc65a9ae6f9340c0fdfd8186515a84561504202d64658`
- **Historical `f0d0` Canonical Record SHA-256:** `8f7fa5fb14e6e1b12eb72d5de2aa3a931b8e292496984dc7a652c1f5b4cc9fa1`
- **Reviewed 11-File Aggregate SHA-256:** `dde3e83561c98b422ce56459c534ea3e3247264c11b60eacc32bba71299b6a66`
- **Tests:** `7/7 PASS` under `-B` and `7/7 PASS` under `-B -O`; `0` workstation path leaks; `0` fresh predictive outcomes executed prior to Commit 2.
