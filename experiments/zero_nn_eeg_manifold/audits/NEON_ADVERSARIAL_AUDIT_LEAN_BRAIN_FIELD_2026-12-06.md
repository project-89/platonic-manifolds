# Cold Adversarial Lean 4 Referee Audit (Rounds 1 & 2) — `ZeroNNBrainFieldReconstructionLaws.lean`

*Archived verbatim from independent cold adversarial Lean 4 referee (`69092d0e-e01a-45ff-91cd-4ee8f11e046b`, `2026-12-06`). Module: `foundation/Foundation/Rung0_Substrate/ZeroNNBrainFieldReconstructionLaws.lean` (`Edges 12–17`, 18 theorems).*

---

## Round 1 Verdict: **REJECT (MUST FIX)** — 0 P0 kernel/soundness bugs, **3 P1 statement-tightness/vacuity defects** (`16b`, `15c`, `13b`), and **5 P2 docstring/notation nits**

1. **P1-1 (`16b`, `linear_gaussian_fisher_information_dpi`):** Hypothesis `(L * R * Lᵀ) * S_L_inv = 1` was vacuous in the sparse-to-dense `n_v > n_o` virtual-lifting regime (`4 -> 64`) where `L * R * Lᵀ` is singular. Recommended weakening to Moore–Penrose range identity `(L * R * Lᵀ) * S_L_inv * L = L`.
2. **P1-2 (`15c`, `perimeter_arc_extrapolation_amplification_witness`):** Existential statement omitted the explicit top-2-row restriction conjunct `(∀ (i j : Fin 2), Φ_obs i j = Φ ⟨i.val, by omega⟩ j)` linking `Φ_obs` to `Φ`.
3. **P1-3 (`13b`, `manifold_projection_anatomical_leak_mse_crossover`):** `projMSE` / `rawMSE` were defined directly via `let` shortcut instead of deriving `wienerErrorCov C_S C_S (C_S + σ2 • 1) P = Q * C_S * Qᵀ + P * (σ2 • 1) * Pᵀ` and `wienerErrorCov C_S C_S (C_S + σ2 • 1) 1 = σ2 • 1`.
4. **P2-1..P2-5:** `14a` docstring parenthetical, `15b` explicit equality at `σ = √λ`, `17c` Part 1 `.conjTranspose` uniformity, `17b` Part 2 general `W`, and header `CoherenceLLMPlugAndPlay` namespace / `L¹` TV docstring.

---

## Round 2 Verdict: **APPROVE** (0 P0 · 0 P1 · 0 P2 remaining)

### Independent Re-Verification Summary
1. **Kernel, Axiom & Hygiene Check (PASS):**
   - Executed `cd foundation && lake env lean Foundation/Rung0_Substrate/ZeroNNBrainFieldReconstructionLaws.lean` directly from disk: **exit code `0`, `0` errors, `0` warnings**.
   - All **18/18** theorems (`12a–17c`) depend strictly on `[propext, Classical.choice, Quot.sound]` (`0 sorry`, `0 admit`, `0` custom axioms, `0` local path leaks).
2. **All 3 P1 Findings Verified Resolved:**
   - **P1-1 (`16b`, lines 1221–1280 & `NodeMeta` line 1595):** Hypothesis weakened to `(hSL_gen : (L * R * Lᵀ) * S_L_inv * L = L)`, making Fisher-information Loewner DPI non-vacuous in the sparse-to-dense `n_v > n_o` virtual-lifting regime (with invertible `S_L` as a special case). Docstring and `NodeMeta` aligned.
   - **P1-2 (`15c`, lines 1053–1101):** Top-2-row restriction `(∀ (i j : Fin 2), Φ_obs i j = Φ ⟨i.val, by omega⟩ j)` is now explicitly enforced inside the existential statement and proved directly against the witness.
   - **P1-3 (`13b`, lines 522–579):** Added `(hCS : C_Sᵀ = C_S)`, defined `projErrCov` and `rawErrCov` via Edge 12's `wienerErrorCov C_S C_S (C_S + σ2 • 1)`, and formally proved both exact covariance identities (`projErrCov = Q * C_S * Qᵀ + P * (σ2 • 1) * Pᵀ` and `rawErrCov = σ2 • 1`) before taking traces and proving the exact MSE crossover iff.
3. **All 5 P2 Findings Verified Resolved:**
   - **P2-1 (`14a`, lines 650–655):** Erroneous `≤ finrank V` parenthetical removed; docstring matches statement exactly.
   - **P2-2 (`15b`, lines 1001–1003, 1039–1043):** Exact attainment `Real.sqrt lam / ((Real.sqrt lam) ^ 2 + lam) = 1 / (2 * Real.sqrt lam)` added to the theorem statement and proved.
   - **P2-3 (`17c`, lines 1448, 1458, 1474–1475):** Part 1 unified to `(W.map Complex.ofReal).conjTranspose`, matching Part 2's Hermitian cross-spectrum `W S_obs Wᴴ`.
   - **P2-4 (`17b`, lines 1431–1434):** Part 2 generalized to arbitrary `W : Matrix (Fin n_u) (Fin n_o) ℝ`, matching the docstring.
   - **P2-5 (lines 25 & 1121):** Namespace fixed to `CoherenceLLMPlugAndPlay.ridge_tuning_fork_optimality_and_zero_drift`, and `finiteTV` explicitly documented as `L¹` total variation (`2 * TV_prob`).

Module is kernel-clean, non-vacuous across all 18 theorems, and ready to wire into `foundation/Foundation.lean` and regenerate `foundation/generated/registry.yaml`.
