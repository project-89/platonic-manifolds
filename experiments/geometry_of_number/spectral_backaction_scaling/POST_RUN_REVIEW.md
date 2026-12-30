# Post-Run Independent Cold-Start Audit — Experiment R-J15 (`spectral_backaction_scaling`)

## Independent Audit Record

- **Cold-Start Post-Run Auditor:** Astra (`codex / gpt-6.3-astra`, `reasoningEffort: high`)
- **Audit Thread (Verbatim Link):**
  [R-J15 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A66241e95-5409-4bb7-8101-ef1f5b78b0b6%3Adelegate-task%3Arj15-postrun-audit-astra)
- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 3 P2`)
- **Evidence Promotion:**
  - Empirical study (`results/geometry_of_number/spectral_backaction_scaling/`): **CLEARED FOR `MEASURED (Audited)`** within the pre-registered finite-size scope (the immutable `ARCHIVE` `summary.json` retains its original pre-audit tag unchanged).
  - Formal Lean 4 companion (`experiments/geometry_of_number/spectral_backaction_scaling_proof/SpectralBackactionScaling.lean`): **CLEARED FOR `PROVEN (Lean 4)`** under its stated mathematical premises (`10/10` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only on `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`).

## Verified Provenance & Immutability

| Artifact | Verified Commit / SHA-256 |
|---|---|
| Pre-Run `PIN` Commit (Astra Round 2 `APPROVED FOR PIN`) | `35d6682e2ebf47630012af0759239797bf97f4cb` |
| Immutable `ARCHIVE` Commit (`ARCHIVE^ == PIN`, 4 receipt files only) | `fb14c0a082934f8f3862417f663d2fceffcaff1e` |
| `Foundation` HEAD | `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` |
| Locked 12-File `pre_run_bundle_sha256` | `69d8bfb705b7f3908729c16501c50061fea666066650ff09a9c44fb9deff6278` |
| `results/.../summary.json` | `8907b636a1be055af8b2694eb354b2d948d0813353d94e5fa830637135504142` |
| `results/.../per_world.jsonl` | `d2921babb30398dd89cf9782f312869a5ff388213f858436049d96b7f2862f70` |
| `results/.../raw_arrays.npz` | `43e647b5f2cf138b6a244556b0409e949df7cc8596421b67a18b93f83444b56a` |
| `results/.../receipts.sha256` | `e5b1b4d21f8f6d0b6392906ecc4be7897fe6387e542b55c9a7ec4f1174332472` |
| `SpectralBackactionScaling.lean` | `da6d5c00dabd3f84792dd5c67d8102b9552af41cef353420029fcc83a9d328a4` |
| `spectral_backaction_scaling_proof/receipt.json` | `ee01652464c857b5b1f9776ed907ca3029f461cf19e4a4ff3d6707cb1f61663c` |

## Clean-Room Verification Summary

1. **Independent Clean-Room Recomputation (Zero Imports from Experiment Code):**
   - Independently reconstructed all **`49/49` pre-registered checks across all `4/4` gates** directly from `per_world.jsonl` and `raw_arrays.npz` (NumPy + SciPy only) — **exact agreement** with archived `summary.json`, including all `11/11` paired `36W / 0L / 0T` finite-bank comparisons.
   - Independently recomputed Gate 4 raw bulk `<r>`, Gaussian-CDF unfolding, `P(s < 0.25)`, all three Wigner-surmise KS distances, nearest-reference classifications (`108/108` across Melted/Sym/Ascent; `34/36` Poisson + `2/36` GOE at `q = 263, 433` on Matched Ring), and `Sigma^2(L = 3.0)` directly from raw archived eigenvalues: **`144/144` spectra × `8` diagnostic fields + `72/72` spectral-objective endpoints agreed exactly**, all `360/360` NPZ arrays finite, `min_unfolded_diff = 7.150141e-06 > 0`.
   - Independently verified Gate 1 trajectories using SciPy Bessel functions (`refine_ratio ~ 0.2000`, `bal_prod ~ 1.424e-10`).
2. **Formal & Deterministic Replay Verification:**
   - Independent Lean `check.py` (`-B` and `-B -O`, `leanprover/lean4:v4.31.0-rc1`): **`10/10` verified, `0 sorry`, standard axioms only**.
   - Independent unit tests (`-B` and `-B -O`): **`7/7` passed**.
   - Independent targeted deterministic replay across all 6 octave endpoints (`q = 211, 277, 401, 463, 809, 877`) + all 4 Gate 1 records: **`18/18` serialized rows and `60/60` NPZ array payloads bit-exact**.
   - Author-verified full sealed replay under both `-B -O` (`577.44s`) and `-B` (`574.25s`): **`BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)`**.

## Non-Blocking P2 Notes & Mandatory Reporting Guardrails (`1..11`)

### Non-Blocking P2 Notes
- **`P2-1` (Archive Accounting):** `112` evaluations comprise `108` prime-clock rows in `per_world.jsonl` (`36` Gate 2 + `36` Gate 3 + `36` Gate 4) plus `1` Gate 1 spot-check panel and `3` Gate 1 ODE records embedded in `summary.json`.
- **`P2-2` (Autonomous Trajectory Terminology):** Gate 1 `work_auto == 0.0` holds structurally by autonomous construction, and `restore_diff == 0.0` tests deterministic rerun agreement from identical initial conditions (not checkpoint serialization or independent total-energy conservation).
- **`P2-3` (Finite-Size Detail):** Self-organized ascent beats the fixed-chiral reference individually on `23/36` clocks (`mean 0.6102 vs 0.5995`), and the matched 1D ring classifies as nearest-GOE on `2/36` clocks (`q = 263, 433`; `34/36` nearest-Poisson); neither affects any registered criterion.

### Mandatory Guardrails (`1..11`)
1. **Finite-size scaling:** `alpha = 0.5` (`1/sqrt(q)`) beats `alpha = 0.0` and `alpha = 1.0` on two deterministic potentials across three finite size bands (`211..877`); asymptotic universality and exponent uniqueness remain open. Companion macroscopic estimates (`alpha_hat = 0.4846` canonical, `0.4108` smooth orthogonal) are preserved alongside direct microscopic exponents (`alpha_micro = 0.4836`, `0.4874`).
2. **Computational-basis symmetry:** `trs_break = ||H^T - H||_F` measures computational-basis transpose symmetry breaking; basis-invariant evidence is provided separately by `<r>`, `P(s < 0.25)`, KS, and `Sigma^2(3)`. A general antiunitary-symmetry exclusion theorem is outside scope.
3. **Seeded symmetry breaking:** Ascent and descent begin from deterministic small nonzero seeds (`±0.04 / sqrt(q)`) off the exact zero critical point (`||grad_Phi S_spec|_{Phi=0}|| = 0.0`); observed behavior is amplification vs. suppression of seeded perturbations.
4. **Ring matching:** The 1D ring constructs Frobenius interaction-norm matching at all `38` updates and at final evaluation; the archived `ring_fro_match_err` (`<= 3.66e-13`) records endpoint error only. The ring serves as a prescribed-strength geometric control rather than a general proof of causal necessity.
5. **Fixed-chiral lift:** Report `asc_minus_fix_by_octave = [+0.0120, +0.0137, +0.0065]`; the three octave means are non-monotonic, so an `O(3/q)` scaling law remains a finite-size interpretation rather than an established asymptotic decay law.
6. **Ensemble boundaries:** `108/108` refers strictly to nearest-KS classification against the three registered reference distributions (finite-size Poisson-like, GOE-like, GUE-like behavior — not random-ensemble membership or asymptotic convergence proofs).
7. **Homeostasis scope:** Report both pure smooth-potential shift commutator decay `[0.020749, 0.006529, 0.001757]` and full live initial-drive values `[0.029595, 0.015661, 0.010989]` (which contain the `1/96` initial Weyl interaction floor).
8. **Attractor scope:** Convergence between `K_0 = 0.25` and `K_0 = 3.50` (`max diff = 1.24e-4`) demonstrates robustness across those two tested initial conditions; global attraction from arbitrary states remains open.
9. **Formal boundary:** `SpectralBackactionScaling.lean` proves conditional scalar CLR laws, fixed-bandwidth two-level curvature, algebraic scaling identities, and component dynamics under stated premises; six-channel adaptive matrix evolution, classifications, and simulator conformance remain empirical (`MEASURED (Audited)`).
10. **Development history & provenance:** Preserve the pre-pin `DEV --smoke` result (`48/49`, missing `g2_canon_collapse_beats_linear` by `0.0006` on 6-prime tiny bands), the actual DEV mean-size ratio `160/77 ≈ 2.078`, the single common scaling anchor `q_mid = 435.5`, and unseen-prime scope specifically with respect to prior spectral-clock use (`251` excluded conservatively).
11. **Broader claims:** Establishes a finite deterministic living-coupling experiment only — zero claims toward the Riemann Hypothesis, asymptotic universality, general intelligence, or cryptography.
