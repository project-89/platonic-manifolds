# Round-3 Cold Adversarial Audit Brief (`zero_nn_eeg_manifold` v3, `2026-12-03`)

You are an independent, cold, strictly read-only scientific and formal-methods referee auditing **v3** of `platonic-manifolds/experiments/zero_nn_eeg_manifold/`. Do NOT edit or create any files; inspect the workspace artifacts directly and report your honest verdict.

## Prior Context (Round-2 Audits to Check Closure Against)
- `platonic-manifolds/experiments/zero_nn_eeg_manifold/audits/OPUS55_ADVERSARIAL_AUDIT_ROUND2_2026-12-03.md` (Round-2 verdict: `BLOCK` on `P0-A` warm-start lock bypass, `P0-B` Lean build reproducibility/tier label, plus Lean v2 depth/fidelity critiques and `D3E`/`F3c` reporting gaps)
- `platonic-manifolds/experiments/zero_nn_eeg_manifold/audits/NEON_ADVERSARIAL_AUDIT_ROUND2_2026-12-03.md` (Round-2 verdict: `PASS WITH MINOR CAVEATS` with mandatory duration-confound disclosure on `F3c` Step 4 firewall, plus Lean v2 caveats and Muse test isolation)

## Primary Artifacts to Audit in Round 3
1. **Lean 4 Companion Module v3 (35 theorems — 15 new in v3):**
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/lean_edges/FailureEdgeTheorems.lean`
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/lean_edges/verify_lean_edges.sh`
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/lean_edges/LEAN_BUILD_AXIOM_RECEIPT.txt`
   - Specifically scrutinize the **15 new v3 theorems**:
     - Edge 1 Riemannian/Berger (`1f` `symmetric_whitening_log_spd_orthogonal_invariance`, `1g` `rank1_berger_source_surge_log_spd_obstruction`, `1h` `rank1_alpha_deflation_cancels_berger_surge`)
     - Edge 1 Living-Mind CLR (`1i` `clr_unconstrained_absorbing_collapse`, `1j` `clr_self_reinforcing_absorbing_basin`, `1k` `clr_class_share_guard_prevents_capture`)
     - Edge 2 Anti-Concentration (`2e` `paley_zygmund_finite_prob`, `2f` `fourth_moment_fourwise_indep_sum`, `2g` `high_dim_knn_anticoncentration_lower_bound`)
     - Edge 3 Goldilocks Corridor (`3e` `rmsnorm_pos_scale_invariant`, `3f` `prenorm_two_sided_asymptotic_collapse`, `3g` `prenorm_goldilocks_norm_corridor`)
     - Edge 5 Probabilistic `√(log |V|)` Hubness Ceiling (`5c` `indep_vocab_max_exceedance_lower_bound`, `5d` `vocab_log_hubness_failure_ceiling`)
     - Edge 6 Full Z-Score Variance Shrinkage (`6c` `block_full_zscore_variance_shrinkage_amplification`)
2. **Forensic Ledger, Findings Report & Automated Gate:**
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/FAILURE_EDGES_AND_EXPERIMENTAL_PROTOCOL_2026-12-03.md`
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/FINDINGS_DEPTH_ANATOMY_AND_PUBLIC_BENCHMARKS_2026-12-03.md`
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/verify_receipts_and_invariants.py`
3. **Round-2 Empirical & Muse Closure Targets:**
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/muse_engine.py` (`warm_start_from_canonical`, `connect`, `save_session`)
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/test_muse_engine_invariants.py`
   - `platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_f3c_kunz_preregistered_causal.py` & `results_pilot_f3c_kunz_preregistered_causal.json` (Step 4 duration-free `180`-bin causal firewall & 2×2 without `log1p(T)`)
   - `AGENTS.md` (six-tier epistemic grading policy in §4)

## Required Audit Deliverable
Return a concise, ruthless, file-and-line-cited Round-3 report containing:
1. **Verdict:** `PASS`, `PASS WITH MINOR CAVEATS`, or `BLOCK` (with explicit justification).
2. **Round-2 Blocker & Finding Closure Matrix** (verify `Opus P0-A`, `Opus P0-B`, `Neon dur_go` confound, `D3E` reporting, `F3c` QA2 retraction, `muse_studio` test isolation).
3. **Deep Mathematical & Formal-Methods Critique of the 15 New Lean 4 v3 Theorems:**
   - Are any hypotheses vacuous, contradictory, or secretly assuming the conclusion?
   - Do `1f–1h` genuinely fix `1d` (polar factor `Q ∈ O(n)` + spectral `cfc Real.log` + rank-1 Berger power surge)?
   - Do `1i–1k` genuinely model CLR absorbing collapse vs. `muse_engine.py`'s class-share guard?
   - Do `2e–2g` genuinely establish the anti-concentration lower bound completing a two-sided `Θ(√d_η)` phase transition with `2b`?
   - Do `3e–3g` genuinely resolve the `3d` vs. `Pilot D3E` Exp A mismatch?
   - Do `5c–5d` genuinely deliver the probabilistic `√(log |V|)` hubness ceiling contrasting `5a`?
   - Does `6c` genuinely model full z-score variance shrinkage under label-prior shift?
   - Are the build script, receipt, SHA256, `0` warnings / `0` errors / `0 sorryAx`, and `AGENTS.md §4` tier framing honest and reproducible? (If you have shell access, verify independently; if not, state clearly that verification was static.)
4. **Remaining P0 / P1 / P2 Issues** (if any).
