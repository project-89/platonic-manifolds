# Experiment `R-J6` Independent Pre-Run Adversarial Review (`REVIEW.md`)

- **Experiment:** `R-J6` (*The Living Harmonic Wave Sieve: Subharmonic Prime Isolation, Symplectic Wave Resonance, and Waveguide Cascade Extinction*, slug `living_wave_sieve`)
- **Pre-Run Reviewer:** Cold-start read-only `gemini-4-neon` (`thought_level: "xhigh"`)
  - *Dispatch note:* Initial cold dispatch to `codex` (`gpt-6.3-astra`, `cyberAccessProgram: "standard"`, [R-J6 Pre-Run Adversarial Review (Round 1, Codex)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A6299dd7d-8684-44f8-8cd1-9b77973a79f7%3Adelegate-task%3Arj6-prerun-review-r1-codex)) returned `REVIEW NOT COMPLETED` without opening files or running tests because its automated safety classifier flagged small-integer factor-recovery wording (`d <= 53`). The full cold pre-run adversarial review was therefore executed on `gemini-4-neon` (`thought_level: "xhigh"`), keeping `claude-opus-5-6` (`effort: "high"`) strictly reserved for the cold post-run independent audit.
- **Sealed Confirmatory Namespace Custody:** Zero confirmatory seeds (`>= 1300000`) were opened or executed during pre-run development or review.

---

## Round-1 Cold Adversarial Audit ([R-J6 Pre-Run Adversarial Review (Round 1, Gemini Neon XHigh)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A6299dd7d-8684-44f8-8cd1-9b77973a79f7%3Adelegate-task%3Arj6-prerun-review-r1-neon-xhigh))

- **Candidate Bundle Audited:** `4501d7a818541f18162b0245a4fbe3a0f0c54e5126cf269fd03ddf7a213a708d`
- **Round-1 Disposition:** `REVISIONS REQUIRED` (`1 P0 · 2 P1 · 3 P2`)
- **Verified Clean in Round 1:**
  - All `14/14` Lean 4 declarations verified (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only) against pinned `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` under both `python3 -B` and `python3 -B -O`.
  - Zero train/test or label leakage across Gates 1–4 (`DEV_SEEDS` strictly disjoint from `>= 1300000`, zero bare `assert`s, zero neural-network imports, carrier wave strictly OFF at passive waveguide readout, `shifted_clr_cost` pole-canceling quadrature accurate to `8.19e-15` vs `scipy.integrate.quad`, exact decay-rate matching across `living_clr` and leaky rivals, exact `43`-check statistical evaluator).
- **Findings & Exact Fixes Applied Before Round 2:**
  1. **`P0-1` (Stage-2 operator mobility `eta_lb_fine` RK2 CFL violation & random-noise Gate-1 audit blind spot):**
     - *Issue:* Stage 2 scaled vertex mobility by `(sig / sig_c)^2` (`eu_t`) as `sig` cooled `5.09×` (`25.9×` stiffer Hessian), but left `eta_lb_fine = 0.04` unscaled on `(gl, gb)`, which sum over `~50` edges per channel (`CFL ~ 66.4 > 2.0`), causing period-2 operator chatter on crystallized states (`min_dF = -18.95`, `K_true` eroded from `~1.49` to `~0.11`) while escaping Gate 1's `O(1)` random-noise audit.
     - *Fix:* Applied `(sig / sig_c)^2` CFL-invariant scaling to operator mobility in both Stage 1 (`min(eta_lb_coarse, 0.012 * (sig / sig_c)^2)`) and Stage 2 (`eta_lb_fine * (sig / sig_c)^2`), and upgraded `audit_manybody_autonomous_and_rk2` to warm-cool a 2-start anonymous batch to `t = t_cool2` so Gate 1 directly audits the actual stiff near-crystallized Stage-2 regime (`K_true ~ 1.49`, `|dx_true| << sig_f`).
  2. **`P1-1` (Dynamic external-work integration in Gate-1 autonomous audits):**
     - *Issue:* `audit_manybody_autonomous_and_rk2` and `audit_waveguide_ode` returned literal `"work_auto": 0.0`.
     - *Fix:* Both audit routines now dynamically evaluate schedule derivatives (`cosine_cool(t_cool2 + t, t_cool2)`) and accumulate actual external power (`|∂F/∂σ · σ̇ + ∂F/∂τ · τ̇|` and `|K · Δc_drive|`) across every autonomous step.
  3. **`P1-2` (Epoch-1 `26 * lam1` cavity mislabeled as duplicate Epoch-2 prime `19` in Gate 4):**
     - *Issue:* `26 / 1.37 = 18.9781` satisfied `|L / lam2 - 19| = 0.0219 < 0.03` (`~4×` outside the physical carrier Airy HWHM `0.0056`), labeling two tubes as `19` (`sum(is_ep2_prime) = 15`).
     - *Fix:* Tightened `worlds.py:324` coincidence tolerance to `< 0.005` (carrier Airy HWHM) and added an explicit unit-test assertion `sum(w_ms.is_ep2_prime) == 14`.
  4. **`P2-1`, `P2-2`, `P2-3` (Formal-to-empirical scope boundaries, protocol synchronization & unused variable cleanup):**
     - Added the explicit linear matrix-step identity conjunct to `stormerVerlet_symplectic_and_shadow_conserved` in `LivingWaveSieve.lean` (re-verified under `-B` and `-B -O`); documented the `k_obs_seed = 0.006` + `1.5%` jitter bridge, abstract chain-rule / fixed-field slice vs non-reciprocal cascade RK2 refinement, and numerical `airyZeroDC` circle-mean check in `PROTOCOL.md` §5 and `living_wave_sieve_proof/README.md`; synchronized all 43 check floors and Gate-4 `online_simple_ac` diagnostic transparency in `PROTOCOL.md` §§1, 3; and removed unused `pulse_k` in `audit_waveguide_ode`.

---

## Round-2 Cold Final Verification ([R-J6 Pre-Run Final Verification (Round 2, Gemini Neon XHigh)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A5bbab8b7-afbe-454a-b569-d8cf8398c9fa%3Adelegate-task%3Arj6-prerun-review-r2-neon-xhigh))

- **Final Disposition:** **`APPROVED FOR PIN`** (**`0 P0 · 0 P1 · 0 P2`**)
- **Verified Locked 12-File `pre_run_bundle_sha256`:** `66f5ec78985091f602c4ad068acf16a41fa9d4bf23eb171b96af789a9d874664`
- **Verified Lean 4 Proof (`LivingWaveSieve.lean`):** `682a8a3750187e76065698987d15047fb96959842cbe8ee52b350a4e63822811` (`14` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified against `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` under both `python3 -B` and `python3 -B -O`)
- **Independent Round-2 Closures & Stress Checks:**
  - `P0-1` **CLOSED:** Confirmed `(sig / sig_c)^2` operator mobility scaling (`CFL_b(S2) = 0.520..0.554 < 2.0`, `CFL_l(S2) = 0.059..0.169 < 2.0`, `est_CFL_b(S1_cold) = 0.937..0.998 < 2.0`, settled `med K_true = 1.4930..1.4982`), warm-cooled crystallized Gate-1 audit passing `5/5` DEV seeds (`min_dF_auto >= +5.495e-4`, `refine_ratio = 0.2413..0.2457 <= 0.30`, `balance_err = 5.431e-5..7.952e-5 <= 1e-4`), and `run.py --smoke` passing all `29/29` non-Holm checks (`18/18` Gate 1 + `11/11` capability floors across Gates 2–4) strictly on `DEV_SEEDS`.
  - `P1-1` **CLOSED:** Confirmed dynamic `cosine_cool` schedule-derivative external-work integration (`work_auto == 0.0`, finite-difference derivative checks matching to `<= 8.37e-11`).
  - `P1-2` **CLOSED:** Confirmed `< 0.005` carrier Airy HWHM coincidence tolerance yields exact `14` Epoch-2 prime cavities `[2..43]` across `24/24` `DEV_SEEDS`.
  - `P2-1`, `P2-2`, `P2-3` **CLOSED:** Confirmed Störmer–Verlet linear matrix-step identity conjunct in `LivingWaveSieve.lean`, formal-to-empirical scope boundaries in `PROTOCOL.md` §5 and `living_wave_sieve_proof/README.md`, 100% synchronization across all `43` primary checks and Gate-4 `online_simple_ac` diagnostics, `0` bare `assert`s, `0` neural-network imports, `0` path leaks, and `0` confirmatory seeds `>= 1300000` opened prior to `PIN`.
