# Experiment MS-2 (`inertial_wave_handoff`)

**Inertial Wave-Carrying Living Lattices, Symplectic-Momentum Kirchhoff Scale Handoff, Radiated Stair-Step Ripple Persistence, and the Damping Crossover Back to `MS-1`**

- **Epistemic Status:** **`MEASURED (Audited)`** (Sealed Confirmatory Suite: `PASS`, `4/4` gates, `46/46` checks, `14/14` unanimous Holm–Bonferroni sign tests) · **`PROVEN (Lean 4)`** (`12/12` declarations, `0 sorry`, standard axioms only)
- **Philosophy:** 100% pure physics, mathematics, and geometry — zero neural networks, zero backpropagation, zero trained weights, strictly on a living coupled-oscillator lattice ($\dot{K}_e \neq 0$ under unified alignment-coupled `CliffordCLR`).
- **Pre-Registered Protocol:** [`PROTOCOL.md`](PROTOCOL.md) · **Pre-Run Audit (3 Rounds):** [`REVIEW.md`](REVIEW.md) · **Post-Run Audit:** [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md) · **Replay Guide:** [`REPLAY.md`](REPLAY.md) · **Formal Companion:** [`../inertial_wave_handoff_proof/InertialWaveHandoff.lean`](../inertial_wave_handoff_proof/InertialWaveHandoff.lean)

---

## Conceptual Summary

In Experiment `MS-1`, overdamped first-order living lattices showed that smooth harmonic Kirchhoff scale handoff cut immediate coarse-to-fine split error by `65.4%`, yet strong parabolic friction erased flat `rigid_lift` stair-steps before the final measurement. Experiment `MS-2` tests the physical prediction from `MS-1` Guardrail 1 by adding inertia ($m = 1$) so the living lattice carries travelling waves:

1. **Isolated Pure-Damping Crossover (Gate 2B) & Driven Fluxon Regimes (Gate 2A):** Holding initial wave packet, zero drive/pinning, step size, horizon, and split schedule identical while varying **only friction $\gamma$** collapses the equal-DOF advantage of harmonic Kirchhoff lifting smoothly from `1.53×` (`E_rad`) / `1.63×` (`E_highk`) at $\gamma = 0.02$ (`16/16` wins, `p_holm = 6.10e-5`) to `1.006×` at $\gamma = 14.00$ (above the homogeneous linearized reference-lattice nonzero-mode bound $2\sqrt{8 J_{\text{eq}}} \approx 12.44$). On driven $2\pi$ Josephson fluxons, the advantage peaks at `2.53×` `E_rad` / `2.89×` `E_highk` (`16/16` wins) at $\gamma = 0.20$ and crosses back to `1.001×` at $\gamma = 4.00$.
2. **Kinetic Neutrality vs. Harmonic Velocity Lifting (Gate 4):** Reconstructing both phase and velocity harmonically (`kirchhoff_full`) gives the lowest error at the instant of a split (`0.0146 < 0.0338 < 0.0790`), yet injects `+0.0213` mean kinetic energy per split-active step. Across `51.2` repeated splits in ultra-low-damping ($\gamma = 0.015$) Goldstone wave packets on an identical equal-DOF mask, kinetic-neutral lifting (`kirchhoff_kinetic_neutral`, $\Delta T_{\text{kin}} \le 7.1 \times 10^{-15}$) beats `kirchhoff_full_matched_mask` on **`18/18` (`100%`)** of unseen worlds (`4.47` vs. `4.95` `E_rad`, `p_holm = 1.91e-5`). Free-running `rigid_lift` triggers ripple cascades that bloat active DOF to `54.1%` (peak `91.2%`) vs. `46.1%` (peak `66.3%`, `18/18` wins) and block wake re-condensation (`9.8` vs. `14.9` completed `C → F → C` cycles).
3. **Living Plasticity & Honest Resolution-Budget Tradeoff (Gate 3):** Across `24` unseen lightly damped fluxon and 2D Sine-Gordon pulse worlds, kinetic-neutral Kirchhoff lifting sweeps all `5/5` Holm–Bonferroni tests **`24/24`** (`p_holm = 2.98e-7`), with living `CliffordCLR` outperforming frozen bonds (`frozen_k`) by **`18.6×`** on fluxon `E_rad` (`4.71` vs. `87.53`) and **`11.4×`** on phase RMS (`0.0487` vs. `0.5553`). On localized pulses (`sg_pulse`), free-running `rigid_lift` spends extra fine resolution (`54.4%` vs. `52.3%` DOF) to reach slightly lower terminal `E_rad` (`3.74` vs. `3.95`), whereas on strictly equal DOF (`rigid_matched_mask`) kinetic-neutral lifting wins **`12/12` (`100%`)** (`3.95` vs. `4.76`).

---

## Sealed Confirmatory Scorecard (`61` Unseen Worlds + `1` Spot Panel)

| Gate | Scope (`SEALED_CONFIRM`) | Checks | Holm Tests | Headline Result |
|---|---|---:|---:|---|
| **Gate 1** | 10 formal witnesses + 3 autonomous living ODE scales | `12/12` | — | 2nd-order Strang ratios `0.2500`, `max_symp_mom_drift = 8.2e-15`, exact 2D BVP ramp recovery `2.22e-16` |
| **Gate 2** | `16` worlds (`64` fluxon + `64` isolated pure-$\gamma$) | `12/12` | `4/4` (`16W/0L`, `p=6.10e-5`) | Fluxon `2.53×` `E_rad` / `2.89×` `E_highk` at $\gamma=0.20$; isolated pure-$\gamma$ `1.53× → 1.006×` crossover |
| **Gate 3** | `24` worlds (`12` fluxons + `12` 2D SG pulses) | `12/12` | `5/5` (`24W/0L`, `p=2.98e-7`) | Equal-DOF `1.52×` `E_rad` / `1.65×` `E_highk`; living beats frozen fluxon by `18.6×` `E_rad` & `11.4×` phase RMS |
| **Gate 4** | `18` ultra-low-damping Goldstone wave packets | `10/10` | `5/5` (`18W/0L`, `p=1.91e-5`) | Equal-DOF `1.63×` `E_rad` / `1.88×` `E_highk` vs rigid; kinetic-neutral beats full harmonic `18/18`; `46.1%` vs `54.1%` DOF |

---

## Immutable Provenance & Deterministic Replay

- **PIN Commit:** `8d18a20eb538e3ca2040aca2de09fd304d46189a` (`pre_run_bundle_sha256 = 1767c5874bc8b15eee7f8d98abae460a400b0bce3c8b35c0d77c2cc7b847885d`)
- **ARCHIVE Commit:** `cc525cb1727957801f31b48ac6016e3d899183a2` (`ARCHIVE^ == PIN`, 4 receipt files under `results/multiscale_living_coupling/inertial_wave_handoff/`)
- **Bit-Exact Verification:** Independently replayed to `4/4` identical SHA-256 receipts under both `python3 -B -O` and `python3 -B` (see [`REPLAY.md`](REPLAY.md)).
- **Interactive Comparison Dashboard:** [`../../../results/multiscale_living_coupling/inertial_wave_handoff/comparison.html`](../../../results/multiscale_living_coupling/inertial_wave_handoff/comparison.html)
- **Guardrails:** See [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md) §3 for all 8 explicit scientific guardrails bounding finite-lattice numerical scope, error-energy proxy interpretation, free-running pulse DOF tradeoffs, positive elastic split topology jumps, and formal-vs-empirical boundaries.
