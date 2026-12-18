# M3D-18 Pre-Run Adversarial Review — Round 1 (Astra, Cold-Start)

**Reviewer:** Astra (`gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only)  
**Date:** 17 December 2026  
**Verdict:** **BLOCK (0 P0 · 2 P1 · 3 P2)** — Evidence ceiling: `PRELIMINARY / EXPLORATORY` (`PROVEN (Lean 4)` for formal theorems under stated premises)

## Story Emerging from the Review

The central question is whether allowing molecules and their environment to reorganize each other produces a useful form of adaptation.

The underlying dynamics passed my review. Both environments evolved stably, the molecular bonds genuinely reorganized, and disconnecting the environment restored the autonomous trajectory. The mathematical companion also compiled successfully.

I recommend holding the full experiment for one focused correction cycle. Some externally driven controls bypass the promised capital check, and their recorded work omits a substantial maintenance cost. I also found that the limited-label pharmacology comparison indirectly uses additional reference labels.

These issues can be addressed without changing the primary hypothesis, physical constants, or statistical thresholds. The predictive hypothesis remains untested.

## Technical Details & Receipts

**R1 verdict — BLOCK (`0 P0 · 2 P1 · 3 P2`)**

### P1 Blockers (Resolved before R2 Verification)

1. **P1-1 — Externally driven controls bypassed discrete certification:**
   - `reciprocal_physics.py` previously disabled `D_lower` certification on `oneway_evolving` and `prescribed_k`, and `reciprocal_transfer.py` omitted 4 control diagnostics (`recip_frozen_l`, `recip_frozen_both`, `recip_rank0_k`, `recip_frozrank_tieavg_k`).
   - **Fix applied:** Enabled `D_lower` certification across ALL modes including `oneway_evolving` and `prescribed_k` (using actual prescribed start/end weights divided by `sup_u.env` while preserving synchronized replay schedules), retained diagnostics for all 11 per-environment evolutionary arms in `reciprocal_transfer.py`, and aggregated `all_controls_certified` in `reciprocal_summary.py`.
2. **P1-2 — Prescribed control work omitted bond maintenance:**
   - `reciprocal_physics.py` previously recorded only gross alignment control work `sum_e dK_e * mean(G_{U,e})` without subtracting telescoping maintenance change `sum_e a_e (M_r(x_{e,T}) - M_r(x_{e,0}))`.
   - **Fix applied:** Recorded `ctrl_work_align`, `ctrl_maint_delta`, and `ctrl_work_net_F = ctrl_work_align - ctrl_maint_delta` separately for `prescribed_k`, plus explicit `oneway_ext_work` for one-way modes.

### P2 Non-Blocking Scientific Qualifications (Documented / Addressed)

1. **Env P `fixed_labels` (`R128`) qualification:** Because Environment P uses all 768 reference labels during adaptation/feature construction before restricting the R128 readout to 128 responses, all P-derived R128 scores are labeled **768-label environment / 128-label readout** and excluded from supervision-matched 128-label claims. No held-out leakage.
2. **Lean tolerance corollary:** Added `certified_reciprocal_step_ascent_tol` to `lean/ReciprocalLattice.lean` directly proving `F(s_0) - k * tol <= F(s_k)` under the numerical `-tol <= D_lower` gate.
3. **Actual native target widths:** Unrestricted native target widths are `1,536D` for Qwen2.5-1.5B L14 and `1,024D` for ZeroNN (implemented faithfully in `reciprocal_transfer.py`, reported explicitly in results).

### Verified R1 Pilot & Check Receipts

- Lean `4.31.0-rc1 -DwarningAsError=true` exit 0, zero warnings, zero `sorry`, axioms `[propext, Classical.choice, Quot.sound]`.
- Independent dense synthetic dynamics agreement within `1.34e-15` across 8 modes; stagewise multiset exact; gain-norm error `2.67e-15`; centered SVD ridge agreement `3.61e-13`; zero-time insertion parity `5.34e-15`; anchor & batch-order drift `0.0`.
- All 67 manifest entries across 61 distinct input paths verified; zero workstation path leaks; 5/5 unit tests passed in `-B` and `-B -O`.
- Preregistration HEAD `e29f828a37bc0da7dad2191c1f0338d1628280d8`; Protocol SHA-256 `f611dfa51c4b0417608d4b312e7e4d57114a89dce186a8a6a6c344c871acbd55`.
