# Experiment `R-J12` — Living Metriplectic Period-Resonance, Multi-Scale Vernier Frequency-Comb Unfolding, and the Classical Debye–Waller / Rayleigh Resolution Horizon

## Story Emerging from the Data

How do you listen to a signal that repeats hundreds of thousands of times faster than your sensors can count — without building hundreds of thousands of separate detectors, without neural networks, and without letting interference bursts or a broken sensor channel fool you? In our previous wave-sieve work, every new tier of scale needed a physically wider bank of resonators. Here we tested a fundamentally different physical mechanism inspired by optical frequency combs and mechanical Vernier calipers: pairing energy-conserving wave circulation with a compact set of small, self-adjusting resonator combs whose tick spacings share no common factor, so overlapping slow snapshots fold an enormous range of fast rhythms into a tiny, fault-tolerant living lattice.

Every single gate and check passed on the very first locked run, reproduced bit-for-bit on independent replay, and passed cold-start verification with explicit guardrails. Using only a small handful of coupled oscillators arranged across seven compact combs, the living lattice pinpointed unknown million-scale rhythms on every single test world despite missing a quarter of its readings, being bombarded by coherent decoy interference bursts, and having an entire sensor comb deliberately jammed with false readings. When we instead layered several overlapping rhythms together with their own harmonic echoes, the living oscillators untangled every true fundamental tone while actively starving the echoes away to near-total silence — and when the medium suddenly stretched its tempo mid-stream, a continuous optical-cavity phase lock tracked the stretch blindly and restored full recovery where an untracked bank fell to zero.

Just as importantly, the living lattice respected nature's real physical boundaries rather than pretending to break them. When clock timing wobble grew past the exact theoretical cutoff where rapid phase oscillations wash themselves out, the living bonds smoothly let go and dropped cleanly to silence instead of hallucinating false answers; turning on a blind reference clock channel rescued shared master-clock drift across every world, while running that exact same controller on independent random timing noise failed honestly every time. Likewise, trying to separate two nearly identical rhythms inside a listening window too brief for their beats to drift apart blurred honestly every time, whereas once the listening window opened wide enough, a two-stage coarse-to-fine zoom resolved both tones cleanly with a tiny oscillator budget.

Comparing the controls reveals exactly what each physical ingredient does: frozen connections collapse completely under coherent decoy bursts, a simpler leaky rule with no survival threshold can still find the right point estimate yet leaves harmonic echoes and corrupted consensus bonds permanently lit, and removing either the multi-comb Vernier folding or Byzantine consensus drops million-scale recovery straight to zero. Next, this exact Vernier frequency-comb architecture is ready to move from deterministic wave simulations onto real-world noisy multi-rhythm streams — acoustic, biomedical, optical, and hardware oscillator benches — while keeping its exact clock-jitter and observation-window boundaries front and center.

---

## Technical Details & Receipts

- **Evidence Tiers:** **`PROVEN (Lean 4)`** (`12` kernel-checked declarations in [`../vernier_comb_period_resonance_proof/VernierCombPeriodResonance.lean`](../vernier_comb_period_resonance_proof/VernierCombPeriodResonance.lean)) + **`MEASURED (Audited)`** (`overall_verdict = "PASS"`, `4/4` gates, `45/45` checks, `16/16` Holm–Bonferroni sign tests across `68` sealed confirmatory worlds).
- **Custody & Provenance (`platonic-manifolds` · `research/faithful-gauge-coherence-capital`):**
  - **Pre-Run Review:** [`REVIEW.md`](REVIEW.md) — Round 1 (`REVISIONS REQUIRED`, `P0: 1 · P1: 2 · P2: 2`) → Round 2 (`APPROVED FOR PIN`, `P0: 0 · P1: 0 · P2: 0`)
  - **Locked `PIN` Commit:** `b077a79572b7dd5d3f780f5a550888690e371097` (`pre_run_bundle_sha256 = 5276b4fea2821d819d13b133dd9aacdfd128663a9a0cb3e27c6fcbd540ec79ef`, `12/12` files)
  - **Immutable `ARCHIVE` Commit:** `702d3b01eca989e40f98636b4cd0330163b3099f` (`ARCHIVE^ == PIN`, strictly 5 files under [`../../../results/geometry_of_number/vernier_comb_period_resonance/`](../../../results/geometry_of_number/vernier_comb_period_resonance/))
  - **Bit-Exact Replay:** Verified `4/4` SHA-256 match under both `python3 -B -O` (`32.5s`) and `python3 -B` (`37.0s`) — see [`REPLAY.md`](REPLAY.md)
  - **Independent Post-Run Audit:** [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md) — **`AUDIT PASSED WITH GUARDRAILS`** (`P0: 0 · P1: 0 · P2: 0`, `45/45` clean-room recomputation with `0.000e+00` diff, `112/112` `.npz` arrays finite)
  - **Visual Dashboard:** [`../../../results/geometry_of_number/vernier_comb_period_resonance/comparison.html`](../../../results/geometry_of_number/vernier_comb_period_resonance/comparison.html)

### Formal Lean 4 Companion (`12` Declarations, `0 sorry`, Standard Axioms Only)
Verified against `Foundation` `1917d80260ef642eff53836c3453ae515a116980` (`leanprover/lean4:v4.31.0-rc1`, `-DwarningAsError=true`) under both `-B` and `-B -O` ([`../vernier_comb_period_resonance_proof/receipt.json`](../vernier_comb_period_resonance_proof/receipt.json)):
1. `unitary_transfer_energy_conservation_and_orbit_eigenmode` ($J$-sector energy conservation & Koopman eigenmode)
2. `metriplectic_jm_orthogonal_energy_and_capital_ascent` ($J + M$ orthogonal decomposition & monotonic Foundation free-capital ascent)
3. `vernier_heterodyne_strobe_folding_identity` (exact integer Vernier strobe phase folding)
4. `comb_tooth_discrete_orthogonality_and_peak` (exact discrete comb-tooth orthogonality)
5. `frame_trust_lorentz_clr_glitch_starvation` (Lorentz frame-trust `clrDrift` glitch starvation)
6. `vernier_multicomb_million_scale_compression_witness` (`119 → 6,678,671` and Byzantine `143 → 1,062,347 > 10^6` compression)
7. `vernier_byzantine_comb_fault_tolerance` (5-of-7 bounded-horizon Byzantine Airy separation across `4/r_cons`)
8. `debye_waller_gaussian_jitter_clr_horizon` ($N_{\max} = \sqrt{2 \ln(r/4)} / (2\pi f_{\mathrm{base}} \sigma_t)$ + exact $\kappa$-fold expansion)
9. `rayleigh_dirichlet_kernel_zero_and_subrayleigh_floor` (Rayleigh zero at $\Delta f = 1/T$ for $T \ge 2$ & overlap $\ge 1/2$ on $\Delta f \le 1/(6T)$)
10. `airy_clock_stretch_lock_and_overtone_extinction` (exact zero-DC Airy phase-lock derivative & subcritical overtone extinction)
11. `maxwell_comb_block_scale_bridge` (direct call to `Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`)
12. `sign_test_holm_rank1_bounds_rj12` (exact `Nat.choose` Holm sign-test probability certificates)

### Confirmatory Four-Gate Results (`68` Sealed Worlds: `[1900000..1900316]`)

| Gate | Scope & Sample Size | Primary Living Result | Key Rival / Control Contrasts | Checks & Holm |
|---|---|---|---|---|
| **Gate 1** | Formal first laws & autonomous $J+M$ ODE (`m ∈ {11, 23, 31}`, `4` worlds) | `max_ej_err = 2.22e-16`, `max_ortho_err = 2.11e-15`, `crt_roundtrip = 0.0`, `debye_err = 0.0`, `work_auto = 0.0`, `bal_q <= 1.95e-7`, `RK2 <= 0.1999`, `restore = 0.0` | All 12 Lean first laws + 3-scale autonomous metriplectic balance verified to machine precision | **`14/14 PASS`** |
| **Gate 2** | Million-scale Vernier Byzantine unfolding (`N* ∈ [10^5, 10^6)`, `143+21` osc, `25%` drops, `25%` coherent decoys, `1` jammed comb, `n = 24`) | `exact = 1.000` (`24/24`), `glitch_auroc = 1.000`, `jammed_detect = 1.000`, `bond_ratio = 23.21×`, `bond_purity = 0.8493`, `composite = 0.9548` | `simple_leaky`: `exact = 1.000`, `purity = 0.7522`, `comp = 0.9257` (`23W/1L`, $p_{\mathrm{Holm}} = 1.49\times 10^{-6}$); `frozen_k`: `exact = 0.000`, `comp = 0.1056`; `classical_fft` / `single_comb` / `non_byzantine_crt`: `exact = 0.000`, `comp = 0.0750` (`24W/0L`, $p_{\mathrm{Holm}} = 2.98\times 10^{-7}$) | **`9/9 PASS`** (`5/5` Holm) |
| **Gate 3** | Multi-rhythm superposition (`3` fund. + `3` overtones) & `1.37×` medium stretch (`n = 24`) | `F1 = 1.000`, `purity = 0.9949`, `freq_rel_err = 9.20e-5`, `ep2_clock_rel_err = 4.26e-5`, `ep2_exact = 1.000` | `simple_leaky` (matched `H_inh`): `F1 = 1.000`, `purity = 0.8416`; `no_overtone_inh`: `F1 = 0.675`, `purity = 0.630`; `frozen_k` (matched `H_inh`): `F1 = 0.607`, `purity = 0.570`; `lomb_scargle`: `F1 = 0.130`, `purity = 0.125`; `untracked_ep2`: `0.000` (all `24W/0L`, $p_{\mathrm{Holm}} = 2.98\times 10^{-7}$) | **`10/10 PASS`** (`5/5` Holm) |
| **Gate 4** | Debye–Waller jitter horizon (`4A`) & Rayleigh blur / hierarchical zoom (`4B`, `n = 16`) | `sub_horizon = 1.000` (`K = 2.057`), `super_horizon = 0.000` (`K = 0.0150`), `active_rescue = 1.000` (`k_sel = 0.9659`), `white_jitter = 0.000` (`K = 0.00745`), `sub_rayleigh = 0.000`, `coarse_only = 0.000`, `zoom = 1.000` (`freq_rel_err = 7.28e-5`, `64` osc) | `frozen_k_active_rescue` (data-dependent linear selectivity): `k_sel = 0.6250`; all `6/6` causal contrasts **`16W/0L`** ($p_{\mathrm{Holm}} = 9.16\times 10^{-5}$) | **`12/12 PASS`** (`6/6` Holm) |

### Mandatory Epistemic Guardrails
1. **Classical wave / comb physics only:** No claims toward quantum period-finding, cryptographic factoring, or violating classical time-bandwidth / information-theoretic limits.
2. **`living` vs. `simple_leaky` point-estimate parity:** Both `living` and `simple_leaky` hit `1.000` exact recovery in Gate 2 and `1.000` F1 in Gate 3A (`frozen_k` collapses to `0.000` and `0.607`); wins over `simple_leaky` reflect `4/r` critical bond starvation (`bond_purity`, `overtone_extinction_purity`, `23.21×` vs `~1.20×` consensus suppression).
3. **Common-mode pilot specificity:** Blind closed-loop jitter expansion (`κ = 4.0×`) requires a shared common-mode master-clock reference and honestly extinguishes (`0/16`) on uncorrelated white jitter of identical marginal variance.
4. **Rayleigh duration fidelity:** Hierarchical comb zoom compresses oscillator count (`64` vs `~480`) strictly inside the super-Rayleigh regime (`T_long > 1/Δf`) and honestly blurs (`0/16`) for `T_short < 1/(6 Δf)`.
5. **Bounded-horizon & synthetic simulation scope:** Byzantine 5-of-7 CRT requires $0 \le N^* < 10^6 < 1{,}062{,}347$; all `68` worlds are deterministic synthetic wave simulations awaiting physical bench validation.
