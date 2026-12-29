# Experiment `R-J12` Formal Proof Packet — `VernierCombPeriodResonance.lean`

- **Evidence Tier:** **`PROVEN (Lean 4)`** (`12` declarations, `0 sorry`, `-DwarningAsError=true`, axioms strictly `[propext, Classical.choice, Quot.sound]`).
- **Pinned `Foundation` Commit:** `1917d80260ef642eff53836c3453ae515a116980` (`leanprover/lean4:v4.31.0-rc1`).
- **Role:** Formal first-law spine for Experiment `R-J12` (*Living Metriplectic Period-Resonance, Multi-Scale Vernier Frequency-Comb Unfolding, and the Classical Debye–Waller / Rayleigh Resolution Horizon*), connecting:
  1. Unitary $J$-sector wave energy conservation & Koopman periodic-orbit eigenmodes (`unitary_transfer_energy_conservation_and_orbit_eigenmode`),
  2. Coupled $J + M$ metriplectic orthogonal energy conservation & living `U(1)` `clrDrift` `MonotoneOn` free-capital ascent (`metriplectic_jm_orthogonal_energy_and_capital_ascent`),
  3. Exact optical/acoustic Vernier heterodyne strobe folding (`vernier_heterodyne_strobe_folding_identity`) and single-comb tooth orthogonality (`comb_tooth_discrete_orthogonality_and_peak`),
  4. Conformal Lorentz frame-trust glitch starvation (`frame_trust_lorentz_clr_glitch_starvation`),
  5. Million-scale Vernier compression witnesses (`119 → 6,678,671` and Byzantine `143 → 1,062,347 > 10⁶`, `vernier_multicomb_million_scale_compression_witness`) and full-comb Byzantine fault tolerance (`vernier_byzantine_comb_fault_tolerance`),
  6. Exact classical **Debye–Waller timing-jitter `clrDrift` resolution wall** $N_{\max}(\sigma_t, f_{\mathrm{base}}, r) = \sqrt{2 \ln(r / 4)} / (2\pi f_{\mathrm{base}} \sigma_t)$ + $\kappa$-fold active jitter-cancellation expansion (`debye_waller_gaussian_jitter_clr_horizon`),
  7. Exact Rayleigh Dirichlet zero & sub-Rayleigh blur floor (`rayleigh_dirichlet_kernel_zero_and_subrayleigh_floor`),
  8. Continuous zero-DC Airy clock-stretch phase-lock & overtone extinction (`airy_clock_stretch_lock_and_overtone_extinction`),
  9. Direct `MaxwellOrganogenesisAndScaleLaws` equal-block bridge (`maxwell_comb_block_scale_bridge`), and
  10. Exact conservative `Nat.choose` Holm–Bonferroni sign-test bounds (`sign_test_holm_rank1_bounds_rj12`).

```bash
python3 -B experiments/geometry_of_number/vernier_comb_period_resonance_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/vernier_comb_period_resonance_proof/check.py --foundation /path/to/foundation
```
