# Post-Run Independent Audit — Experiment `R-J9` (`channel_balanced_wave_sieve`)

- **Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`P0: 0 · P1: 0 · P2: 4`)
- **Independent Cold-Start Auditor:** `gemini-4-neon` (`thought_level: "xhigh"`, strictly read-only)
- **Audited Confirmatory Verdict:** **`PARTIAL`** (`2/4` strict gates `PASS` [Gates 1 & 4], `46/49` literal primary checks `PASS`, `16/16` primary Holm–Bonferroni hypothesis tests `PASS`)
- **Locked `PIN` Commit:** `b2f3dad32bbc85265eed3ceb5b34aa9b64d43c65` (`pre_run_bundle_sha256 = 417348b644e942d2a267ed5b8a6530ca507c571e9b4af56c883b489cfc7ecf23`)
- **Immutable `ARCHIVE` Commit:** `87fd5bcd06d6c5060dbe9350eba23919071981d6` (`ARCHIVE^ == PIN`, `5` archive files only)
- **Pinned `Foundation` Commit:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`19` Lean 4 declarations verified, `0 sorry`, standard axioms only)
- **Full 72-World `-B -O` Deterministic Replay:** **`100% BIT-EXACT`** (`4/4` archive artifacts SHA-256 identical in `5368.3s`)

---

## 1. Provenance, Formal Proof, Recomputation & Replay Receipts

| Audit Layer | Scope | Observed Receipt | Status |
|---|---|---|---|
| Git Provenance (`ARCHIVE^ == PIN`) | `87fd5bcd...^ == b2f3dad3...` | Exactly `5` added files under `results/geometry_of_number/channel_balanced_wave_sieve/`; `0` post-`PIN` edits to code, protocol, or proofs | **PASS** |
| Locked Bundle Digest (`12/12` files) | `compute_bundle_digests()` vs `verdict.json` | Exact SHA-256 match `417348b644e942d2a267ed5b8a6530ca507c571e9b4af56c883b489cfc7ecf23` | **PASS** |
| Archive Sidecar (`receipts.sha256`) | `verdict.json`, `gate1_audit.json`, `per_world.json`, `raw_arrays.npz` | `4/4 OK` (`verdict.json` `dbd26f57...`, `gate1_audit.json` `01ad13da...`, `per_world.json` `32cfa2a9...`, `raw_arrays.npz` `7e5c0f59...`) | **PASS** |
| Formal Lean 4 Companion (`-B` & `-B -O`) | [`ChannelBalancedWaveSieve.lean`](../channel_balanced_wave_sieve_proof/ChannelBalancedWaveSieve.lean) | `VERIFIED 19 declarations, 0 sorry, standard axioms only.` | **PASS** |
| Unit Tests (`-B` & `-B -O`) | [`test_channel_balanced_wave_sieve.py`](test_channel_balanced_wave_sieve.py) | `7/7 OK` in both modes; workstation home / volume / temp prefix scan `0` matches | **PASS** |
| Clean-Room Statistical Recomputation | All `49` checks, `16/16` Holm tests, Wilcoxon, 10,000-draw bootstrap CIs | `0.0` max discrepancy (`16/16` primary Holm tests also survive `TIE_TOL = 1e-14 → 1e-3`) | **PASS** |
| Raw-Array Readout Recomputation | All `240/240` arrays in `raw_arrays.npz` (`(5 + 2 + 3) * 24`) | `0.0` max discrepancy across Gates 2, 3, and 4 | **PASS** |
| Bit-Exact `-B -O` Replays | Independent spot replays across Gates 1–4 + full 72-world `--verify-replay` | `0.0` diff on all spot replays; **`4/4` archive SHA-256 bit-exact across all 72 worlds (`5368.3s`)** | **BIT-EXACT** |

---

## 2. Scientific Scorecard & Mechanistic Per-World Diagnosis (`PARTIAL`: `2/4` Gates, `46/49` Checks)

- **Gate 1 (`19/19 PASS`):** Exact verification of all `19` Lean declarations (`channel_cap_eq_err = 0.0`, `lever_inv_err = 6.94e-18`, `airy_lock_err = 0.0` vs `airy_detuned_d43 = 0.00120`, `warp_mult23_energy_max = 7.69e-5 <= 5e-3`); post-ignition `W = 56 & 68` 8-sector autonomous ODE (`work_auto = 0.0`, quarter-step `bal <= 1.69e-8 <= 1e-4`, production-step `bal_prod <= 1.08e-6 <= 5e-3`, `min_dF >= +5.95e-4`, `refine_ratio <= 0.2498`); crystal-driven Log-Dirichlet ODE (`work_auto = 0.0`, `max|Ψ| = 0.5805 <= 0.85`, `bal <= 2.05e-6`, `mb_refine <= 0.2470`).
- **Gate 4 (`10/10 PASS` — Closes `R-J8` Gate 4 Outright & Confirms Refinements 2 & 3):**
  - **Sub-panel 4A (`2 × 2` Causal Horizon Expansion):** `[3481..4488]` (`59/61/67`-composites) sat at chance on `e2e_w56_d53` (`0.4994`), `e2e_w56_d67_mismatch` (`0.4975`), and `e2e_w68_d53_mismatch` (`0.4949`), jumping to **`0.9520` (`21/24` exact `1.000`, `basis_f1 = 0.9757 >= 0.96`, $p_{\mathrm{Holm}} \le 2.98\times 10^{-6}$)** when **both** organs expanded (`W = 68 → D_max = 67`), while shifting the new blind `>= 71`-rough horizon `[5041..6499]` cleanly to `0.5260`.
  - **Sub-panel 4B (Resonator-Anchored Zero-Oracle `1.37×` Medium Shift):** `e2e_shift_resonator_clr` swept all `3` primary Holm controls `24W/0L` ($p_{\mathrm{Holm}} = 3.58\times 10^{-7}$), reaching **`ep2_ap_purity = 0.9861 >= 0.95`**, **`ep2_basis_f1 = 0.9920`** (`21/24` exact `1.000`), **`ep2_euler_smooth_auroc = 0.9944 >= 0.95`** (vs `0.8257` `e2e_shift_wavetrain_only_rj8_clr`, `17W/7L`, $p_{\mathrm{sign}} = 0.0320$, $p_{\mathrm{Wilcoxon}} = 0.00112$), `ep2_euler_hard_auroc = 0.9777` (vs `0.9323`), and `max_carrier_rel_err = 3.81e-4 <= 1e-3` (vs `2.10e-3`). On the controlled `+0.6%` Organ-1 crystal scale-tilt stress fork, resonator pull-in preserved **`0.9939` purity / `0.9849` smooth AUROC** while wave-train-only R-J8 collapsed to **`0.0002` purity / `0.5071` smooth AUROC** (`24W/0L`, `+0.9937`, $p = 5.96\times 10^{-8}$).
- **Gate 2 (`8/10 FAIL` / `5/5` Holm `PASS`) & Gate 3 (`9/10 FAIL` / `5/5` Holm `PASS`) — Exact Root-Cause Diagnosis:**
  - **`W = 68` Scaling Succeeded (`w68_lever_arm_capture_floor` `PASS`):** `w68_lever_balanced_clr` locked both multipliers on **`24/24` (`1.0000`)** worlds, lifted `log_prime_auroc` to **`0.9219 >= 0.88`** (`70.8%` exact `1.000`, vs `0.8490` `w68_rj8_unscaled_clr`) and `log_factor_acc` to **`0.8542`** (vs `0.7500`), and collapsed `+1` FK phase slips **`7×`** (`29.17% [7/24] → 4.17% [1/24] <= 0.17`, `6-0` paired slip rescue).
  - **Why `W = 56` Missed `2` Floors in Gate 2 (`mult_locked_w56_frac = 0.875 < 0.95`, `log_prime_auroc = 0.8839 < 0.92` / `log_factor_acc = 0.6979 < 0.85`) and `1` Floor in Gate 3 (`euler_4d_hard_auroc = 0.9529 < 0.97`):**
    1. **Clean Ignited Subgroup (`17/24` Gate-2 `W = 56` worlds):** Achieved **`17/17` (`1.0000`) exact `log_prime_auroc`**, `0.9853` `log_factor_acc`, `med_dr = 0.00191`, and `0/17` phase slips (curing both R-J8 `+1` slips `1600106, 1600117`: `0.5714 → 1.0000`).
    2. **Failure Mode A — Stage-2 Horizon Truncation (`4/24` Gate-2 worlds `1600105, 1600111, 1600114, 1600123`, plus Gate-3 `1600215, 1600221`):** Already locked on all `6` channels (`n_mult = 2`) and nearly flat (`G_cap = 0.748..0.977`), but stricter `lam_cap_0 = 0.00045` + `eta_lam_stiff = 0.015` shifted median `t_ignite` from `16.52s` to `20.96s` while `t_stage2_w56 = 31.0s` stopped the clock just before ignition (unlike `W = 68`'s `58.88s` horizon). Extending `t_stage2_w56 = 45.0s` alone in read-only counterfactuals snapped `1600105` to `auc = 1.0000, fac = 1.0000` and `1600215` to `f1 = 1.0000, 4dh = 1.0000`.
    3. **Failure Mode B — Post-Freeze Channel-Weight Turn-On (`3/24` Gate-2 worlds `1600116, 1600120, 1600121`, plus Gate-3 `1600217`):** Because `t_w_start1 = 42.0 > t_cool1 = 36.0`, channel balancing switched on *after* Stage-1 cooling had already frozen `W = 56` (`r_batch = 24`) into weak-multiplier or projectively compressed basins (`0/24` batch replicates locked at `t = 36.0`). Turning CLR and channel balancing on *before* freeze (`t_k_start1 = 22, t_w_start1 = 28 < t_cool1 = 36`, keeping `r_batch = 24` unchanged) snapped `1600116` straight to `n_mult = 2, auc = 1.0000, fac = 1.0000`.

---

## 3. Mandatory Epistemic Guardrails (`P2-1` – `P2-4`)

1. **`P2-1` (Gate 3 `vs_e2e_rj8_unbalanced` Micro-Margin Caveat):** Do not overstate Gate 3's diagnostic `19-5` sign-test win (`p_sign = 0.0033`) over `e2e_rj8_unbalanced_clr`: `16/19` wins are `~1e-5` `ap_purity` micro-margins (`median_diff = +5.69e-6`), with `p_wilcoxon = 0.0640` and `95% CI = [-0.0177, +0.0368]`. (All `16/16` *primary* Holm tests survive `TIE_TOL = 1e-3`.)
2. **`P2-2` (`W = 68` Scaling Scope & Upper-Tail Detachments):** Frame `W = 68` gains over unscaled R-J8 as clearing all pre-registered `W = 68` floors (`0.9219 >= 0.88`, `0.9520 >= 0.90`, `24/24` `mult_locked_w68_frac`) and achieving a `7×` (`6-0` paired, `p_sign = 0.0156`) phase-slip reduction, while noting that paired overall `W = 68` AUROC (`0.9219 vs 0.8490`, `p_sign = 0.227`, `p_wilcoxon = 0.057`) and factor accuracy (`0.8542 vs 0.7500`, `p_sign = 0.073`) remain directional at `n = 24`, `w68_rj8_unscaled_clr` also hit `24/24` `n_mult = 2` (`r_batch = 48`), and `4/24` (`16.7%`) `W = 68` worlds showed upper-tail rigid-block detachments.
3. **`P2-3` (`W = 56` Honest Negative / Regression on Refinement 1):** Report transparently that on `W = 56`, post-freeze channel balancing (`t_w_start1 = 42 > t_cool1 = 36`) tied R-J8 on `mult_locked_w56_frac` (`21/24 = 0.875`) and `log_prime_auroc` (`0.8839 vs 0.8884`, `p = 0.50`) while `t_stage2_w56 = 31.0` truncated `4` un-ignited worlds (`ignited_frac = 75.0% vs 95.8%`, `log_factor_acc = 0.6979 vs 0.8021`).
4. **`P2-4` (Medium-Shift Stress Fork vs Unperturbed Shift & Finite-Basis Scope):** Keep Refinement 3's unperturbed medium-shift improvement (`17-7`, `p_sign = 0.0320`, `p_wilcoxon = 0.00112`; smooth AUROC `0.9944 vs 0.8257`) distinct from the controlled `+0.6%` synthetic crystal-tilt stress fork (`0.9939 vs 0.0002`, `24-0`, `p = 5.96e-8`), and keep all Dirichlet / Euler-product claims strictly bounded to finite resonator clouds ($D_{\max} = 53, 67$) in convergent half-planes ($\sigma = 2.0, 1.55 > 1$) — zero claims toward PNT, analytic continuation to $\mathrm{Re}(s) = 1/2$, or nontrivial $\zeta(s)$ zeros.
