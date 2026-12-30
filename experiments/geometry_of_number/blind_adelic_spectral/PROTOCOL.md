# Experiment `R-J14` Pre-Registered Protocol — Blind Adelic Schur Interference & Multi-Diagnostic Deterministic Spectral Universality

- **Experiment ID:** `R-J14` (`blind_adelic_spectral`)
- **Formal Lean 4 Companion:** `experiments/geometry_of_number/blind_adelic_spectral_proof/BlindAdelicSpectralUniversality.lean` (`10` declarations, `0 sorry`, `-DwarningAsError=true`, axioms strictly inside `[propext, Classical.choice, Quot.sound]`, pinned to `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`).
- **Evidence Tier:** `PROVEN (Lean 4)` for the 10 verified formal declarations under their stated premises; `PRELIMINARY / EXPLORATORY` prior to confirmatory lock and inside the pre-audit archive, eligible for promotion to `MEASURED (Audited)` strictly via independent post-run audit.
- **Direct Motivation (Closing Every `R-J13` Reporting Qualification):**
  1. Replaces `R-J13`'s target-centered 96-candidate bank with a **target-independent contiguous integer candidate layout with a known interior prior** `Ico L (L + 2400)` (`W = 2400 > 2 M = 2310`) and fixed target-independent apparatus bandwidth `BLIND_SIGMA_R = 0.00038`, under **incoherent intensity superposition with common peak-clamped normalization `I / max(1, max I)`**, testing the exact **AM-GM separation window** (`Theorem 1`) where multiplicative Schur beats additive averaging on **both exact point-estimate recovery AND bond purity** — across both single-target interferer clutter (Gate 2) and multi-target superposition with cross-ghosts (Gate 3).
  2. Formalizes the **full 3-generator Adelic Hamiltonian** symmetries (`Theorem 4`, `q >= 11`) and pushes deterministic spectral physics onto **`24` brand-new held-out prime clocks `q in [503..653]`** (zero overlap with `R-J13` DEV, exploratory `101..179`, `R-J13` confirmatory `307..397`, OR the Artin witness ladder `{3..479}`), testing **four complementary random-matrix diagnostics on the same spectra** — bulk `<r>`, small-gap repulsion `P(s < 0.25)`, exact Wigner-surmise CDF Kolmogorov–Smirnov `3 x 3` classification, and long-range spectral rigidity `Sigma^2(L = 3.0)` — plus mixed 6-channel autonomous Weyl purification and a 4-point sampled chiral flux crossover `Phi_scale in {0.0, 0.15, 0.40, 1.0}`.
- **Strict Epistemic Scope:** Pure finite-ring representation theory, multi-scale wave interference on blind contiguous candidate windows (`O(W)` classical evaluation), living `Foundation` `CliffordCLR` dynamics ($dK/dt \neq 0$), and finite-size multi-diagnostic deterministic spectral physics. Zero claims toward proving the Riemann Hypothesis, asymptotic ensemble universality, sub-linear search shortcutting, or cryptographic applications.

---

## 1. Split & Seed Isolation

`DEV` seeds (`< 2,100,000`) and `DEV` Gate-4 primes (`< 101`) are strictly disjoint from sealed confirmatory seeds (`>= 2,100,000`), all prior experiments `R-J1..R-J13`, and confirmatory Gate-4 primes (`>= 503`).

| Gate | `DEV` (`--smoke`) | Sealed Confirmatory (`--confirm`) | Evaluations (`confirm`) |
|---|---|---|---:|
| Gate 1 (Algebra Spot Checks & Coupled $J+M$ ODE) | `1600001..1600003` (`1` panel + `3` ODEs) | `2100001..2100003` (`1` panel + `3` ODEs) | `4` (`1` panel + `3` seeded ODEs) |
| Gate 2 (Blind Contiguous Window AM-GM Single-Target) | `1600100..1600105` | `2100100..2100123` | `24` randomized worlds |
| Gate 3 (Blind Contiguous Window Multi-Target Superposition) | `1600200..1600205` | `2100200..2100223` | `24` randomized worlds |
| Gate 4 (Multi-Diagnostic Spectral Bank & 6-Ch Purification) | `q in (71,73,79,83,89,97)` | `q in (503,509,521,523,541,547,557,563,569,571,577,587,593,599,601,607,613,617,619,631,641,643,647,653)` | `24` deterministic prime clocks |
| **Total** | `22` | `76` (`1` panel + `3` ODE + `48` randomized + `24` deterministic clocks) | **`76`** |

---

## 2. Four Pre-Registered Gates & Pass Criteria

Randomized ensembles (Gates 2 and 3, `n = 24` independent worlds each) use exact one-sided paired sign tests (tie tolerance `1e-6`) with step-down Holm–Bonferroni adjustment per gate at confirmatory $\alpha = 0.01$ (`0.12` in `n = 6` `--smoke`). Gate 4 is strictly deterministic across fixed prime clocks and uses pre-registered finite-bank win counts, classification floors, mean-separation margins, and ensemble reference bands (zero stochastic sign-test p-values).

### Gate 1 — Finite-Dimensional Spot Checks & Autonomous $J + M$ Metriplectic ODE (`12` checks)
1. Selected finite-dimensional numerical spot checks accompanying the Lean 4 receipt (`receipt.json`):
   - AM-GM Schur vs additive separation window (`t = 0.475, m = 0.14, r = 22.0`: additive fails, Schur succeeds, `CLR` starves `(1, m)` & ignites `(t, t)`).
   - Full 3-generator Adelic Hamiltonian `H_3(V, Phi_2, Phi_3, Phi_5, K)` across `q in {11, 23, 31}`: Hermiticity `<= 1e-14`, `K = 0` diagonal `<= 1e-14`, zero-flux transpose symmetry `<= 1e-14`, chiral transpose break `> 1.0`.
   - Mixed 6-channel commutator drives (`3` commuting shifts `<= 1e-14`, `3` Weyl dilations `|c - 1| <= 1e-14`).
   - Wigner-surmise small-gap density hierarchy `p_U(s) < p_O(s) < p_P(s)` on `(0, 1/4]` and CDF `F_GOE(s) < F_Pois(s)` on `(0, 1]`.
   - Rigid picket-fence spectral number variance `Sigma^2 == 0.0` (`<= 1e-14`) and exact shift invariance.
2. Coupled autonomous quantum-classical $J + M$ Metriplectic ODE across `q in {11, 23, 31}` (analytical `dF/dt = D_M >= 0` numerically audited; structurally autonomous `work_auto == 0.0`):
   - `work_auto == 0.0`, `norm_drift <= 1e-12`, `k_min > 1e-4`, `min_df_m > 1e-5`, `bal_quarter <= 1e-4`, `bal_prod <= 5e-3`, BOTH `refine_ratio_k <= 0.30` and `refine_ratio_psi <= 0.30`, and `restore_diff == 0.0`.

### Gate 2 — Target-Independent Contiguous-Window AM-GM Single-Target Interference (`n = 24`, `10` checks, `5` Holm tests)
- **Target-independent contiguous candidate layout with known interior prior:** Candidate bank is the fixed contiguous interval `Ico L (L + 2400)` (`W = 2400`, `L ~ U[100000, 300000)`), with `N_true ~ U[L + 200, L + 2200)`, fixed apparatus `BLIND_SIGMA_R = 0.00038`, compact 4-clock modular horizon `M = 3 * 5 * 7 * 11 = 1155` with Fabry–Pérot Airy resonance sharpness `gamma = 0.91`.
- **Incoherent intensity superposition + single-place interferers (AM-GM regime, Theorem 1):**
  - True target `N_true` sits at balanced amplitude `t_R, t_M ~ U[0.465, 0.485]` on both places (`t^2 in [0.216, 0.235] > 4/22 = 0.1818`, while `t < 0.50`).
  - One louder real-only continuous interferer at `N_jam_R` (`|N_jam_R - N_true| >= 450`, `dist_mod(N_jam_R, N_true) >= 240`, `dist_mod(N_jam_R, r_jam_M) >= 240`) has amplitude `1.00`.
  - One louder modular-only clock interferer at random residue `r_jam_M` (`dist_mod(r_jam_M, N_true) >= 240`) has amplitude `1.00`.
  - On each place, source intensities sum incoherently (`I = g_true + g_jam`) with common peak-clamped normalization `a = I / max(1, max I)` across all arms.
- **Primary Arm (`living_blind_schur_clr`):** Multiplicative Schur drive `c_schur = a_R * a_mod` driving living `Foundation` `CliffordCLR` (`r = 22.0`, threshold `4/r ≈ 0.1818`).
- **Composite Score:** `0.50 * exact + 0.50 * bond_purity` (testing BOTH point-estimate recovery AND concentration purity!).
- **Honest Boundary Checks:**
  - `g2_honest_blind_eval_count`: `eval_count == 2400` (`O(W)` classical evaluation).
  - `g2_honest_center_oracle_blind`: blind geometric center guess `L + W // 2` hits `<= 0.05` exact recovery (sanity check on non-centering; note the known interior prior `[L+200, L+2200)` still excludes 400 boundary integers).
  - `g2_exact_beats_additive_point_est`: living Schur beats `additive_sum_clr` on **exact point-estimate recovery itself** (`exact_living - exact_additive >= 0.50`)!
- **Floors & 5 Holm Rivals (`p_holm < 0.01`):** `exact >= 0.95`, `bond_purity >= 0.95`, `exact_living - exact_additive >= 0.50`, `eval_count == 2400`, `center_oracle_exact <= 0.05`, and Holm-5 beating:
  1. `additive_sum_clr` (`0.5 * (a_R + a_mod)` with identical `CliffordCLR`),
  2. `archimedean_only_clr`,
  3. `modular_only_clr`,
  4. `frozen_k_schur`,
  5. `simple_leaky_schur`.

### Gate 3 — Target-Independent Contiguous-Window Multi-Target Incoherent Superposition (`n = 24`, `10` checks, `5` Holm tests)
- **Conditional feasible-triple distribution:** Exact same contiguous integer window `Ico L (L + 2400)` (`W = 2400`) containing **TWO simultaneous true balanced resonances `N_1, N_2 ~ U[L + 200, L + 2200)`** (`|N_1 - N_2| >= 480`, `dist_mod(N_1, N_2) >= 240`, conditioned on a non-empty feasible jammer set so infeasible pairs such as offsets `(900, 1480)` are rejected cleanly), with one louder single-place real interferer `N_jam_R` (`1.00`) sampled uniformly from all feasible interior positions satisfying `|c - N_i| >= 380` and `dist_mod(c, N_i) >= 240`. Source intensities sum incoherently (`I_R = g_r1 + g_r2 + g_rj`, `I_M = g_m1 + g_m2`) with common normalization `I / max(1, max I)`.
- **Peak Detection Rule (Discrete Local Maxima, Scale-Free, Uniform Across All Arms):** First extract genuine discrete local maxima of final bond strength `K_vec` (collapsing any flat plateau `[i..j]` to a single midpoint `(i+j)//2` so broad unimodal shoulders never spawn false detections), filter by `K >= 0.25 * max(K_vec)` (requiring non-flat contrast `max(K_vec) > 1.05 * median(K_vec)`), and apply greedy descending non-maximum suppression with radius `5`; scored by exact 2-target `F1` and `bond_purity = (K[N_1] + K[N_2]) / sum(K)`.
- **Composite Score:** `0.50 * target_f1 + 0.50 * bond_purity`.
- **Floors & 5 Holm Rivals (`p_holm < 0.01`):** `target_f1 >= 0.95`, `bond_purity >= 0.95`, `exact_both_targets >= 0.90`, `f1_living - f1_additive >= 0.40`, `eval_count == 2400`, and Holm-5 beating `additive_sum_clr`, `archimedean_only_clr`, `modular_only_clr`, `frozen_k_schur`, and `simple_leaky_schur`.

### Gate 4 — Multi-Diagnostic Deterministic Spectral Bank & Mixed 6-Channel Autonomous Purification (`n = 24` unseen primes `503..653`, `16` deterministic checks)
- **Zero random matrix draws; zero stochastic sign-test p-values.**
- **Mixed 6-Channel Autonomous Purification:** Initialize 6 channels (`3` Weyl shift-dilations `W_2, W_3, W_5` + `3` commuting shifts `S^1, S^2, S^3`) at identical `K_0 = 0.25`, driven by each channel's exact measured commutator `c_e = ||[U_e, S_q]||_F^2 / (2 q)` under living `Foundation` `CliffordCLR`:
  - Subcritical `r = 3.2 <= 4`: all 6 channels melt (`K_melted <= 1e-3`).
  - Supercritical `r = 6.5 > 4`: commuting shifts starve (`K_shift <= 1e-3`) while Weyl dilations ignite (`K_weyl >= 2.0`), achieving autonomous `weyl_channel_purity >= 0.9999`.
  - Construct the living purified Hamiltonians `H_living_goe` (`Phi = 0`) and `H_living_gue` (`Phi = (pi/3, pi/5, pi/7)`) directly from the evolved 6-channel bond vector `K_vec`.
  - Include transparent controls: `melted_poisson`, `subcrit_chiral`, `commuting_circ_amp_matched`, `1d_chiral_ring_matched`, **`frozen_k0_chiral` (ALL 6 channels frozen at `K_0 = 0.25` — identical initial topology to living!)**, `frozen_k0_weyl_only` (companion 3-Weyl-only initial diagnostic), `frozen_blind_mixed_6ch` (equal weights across all 6 channels at matched Frobenius norm), `frozen_matched_endpoint` (oracle endpoint equivalence `<= 1e-12`), and a 4-point sampled chiral flux crossover `Phi_scale in (0.0, 0.15, 0.40, 1.0)`.
- **Four Complementary RMT Diagnostics (on strictly monotonic smooth macroscopic Gaussian-CDF unfolded middle-80% bulk spectrum per prime, `sigma = 0.12 * (E_max - E_min)`, `min_unfolded_diff > 0` enforced):**
  1. Nearest-neighbor bulk gap ratio `<r>` (preserving zero gaps as `0.0`).
  2. Unfolded small-gap level repulsion `P(s < 0.25)`.
  3. Exact Wigner-surmise CDF Kolmogorov–Smirnov classification (`argmin {D_KS(Pois), D_KS(GOE), D_KS(GUE)}`).
  4. Long-range spectral rigidity number variance `Sigma^2(L = 3.0)` over 120 sliding unfolded windows.
- **16 Pre-Registered Deterministic Checks (`n = 24` confirm / `n = 6` smoke):**
  1. `g4_mixed_6ch_autonomous_purification`: `max(K_shift) <= 1e-3`, `min(K_weyl) >= 2.0`, `min(weyl_purity) >= 0.9999`, `max(K_melted) <= 1e-3`.
  2. `g4_full_h3_symmetries_and_endpoint_equiv`: `max(herm_err) <= 1e-13`, `max(trs_sym_err_goe) <= 1e-13`, `min(trs_break_gue) >= 1.0`, `max(endpoint_equiv_diff) <= 1e-12`, and `min_unfolded_diff > 0.0` across all spectra.
  3. `g4_r_reference_bands`: `0.35 <= mean(r_melted) <= 0.43`, `mean(r_comm_circ) <= 0.05`, `0.50 <= mean(r_goe) <= 0.56`, `0.57 <= mean(r_gue) <= 0.63`.
  4. `g4_bank_r_goe_vs_melted`: `wins >= 23/24` (`5/6` smoke) AND `mean_diff >= 0.10`.
  5. `g4_bank_r_gue_vs_goe`: `wins >= 21/24` (`5/6` smoke) AND `mean_diff >= 0.045`.
  6. `g4_bank_r_gue_vs_subcrit_chiral`: `wins >= 24/24` (`6/6` smoke) AND `mean_diff >= 0.15`.
  7. `g4_bank_r_gue_vs_frozen_k0`: `wins >= 24/24` (`6/6` smoke) AND `mean_diff >= 0.10` (vs 6-channel `K_0 = 0.25` topology-matched frozen initial state).
  8. `g4_bank_r_gue_vs_1d_ring`: `wins >= 24/24` (`6/6` smoke) AND `mean_diff >= 0.15`.
  9. `g4_small_gap_repulsion_hierarchy`: `mean(P_melted) >= 0.16`, `mean(P_goe) <= 0.075`, `mean(P_gue) <= 0.030`.
  10. `g4_bank_small_gap_goe_lt_melted`: `wins(P_melted > P_goe) >= 24/24` (`6/6` smoke) AND `mean_diff >= 0.08`.
  11. `g4_bank_small_gap_gue_lt_goe`: `wins(P_goe > P_gue) >= 20/24` (`5/6` smoke) AND `mean_diff >= 0.02`.
  12. `g4_ks_3x3_ensemble_classification`: Melted→Pois `>= 22/24` (`5/6`), Sym→GOE `>= 20/24` (`5/6`), Chiral→GUE `>= 20/24` (`4/6` tiny-q smoke).
  13. `g4_rigidity_sigma2_bands`: `mean(Sig2_melted) >= 1.80`, `mean(Sig2_goe) <= 0.90`, `mean(Sig2_gue) <= 0.65`.
  14. `g4_bank_rigidity_goe_lt_melted`: `wins(Sig2_melted > Sig2_goe) >= 24/24` (`6/6` smoke) AND `mean_diff >= 0.80`.
  15. `g4_bank_rigidity_gue_lt_1d_ring`: `wins(Sig2_1d_ring > Sig2_gue) >= 24/24` (`6/6` smoke), `mean_diff >= 0.50`, AND `mean(Sig2_gue) < mean(Sig2_goe)`.
  16. `g4_flux_crossover_ordered`: complete 4-point ordering `mean(r(0.0)) < mean(r(0.15)) < mean(r(0.40)) < mean(r(1.0))` AND `mean(r(0.40)) > mean(r(0.0)) + 0.04`.
