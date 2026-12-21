# Experiment R-J1 Panel 1 Pre-Registered Protocol — Zero-Clamp Co-Evolution & Variational `env`-Gated Blind Wave De-Mixing

*Joint Euler × Riemann Panel 1 protocol (pure physics, math, and geometry; zero neural networks; strictly living lattice `dK/dt ≠ 0`; zero spring clamps anywhere on `[0, T_end]`).*

---

## 1. Scientific Motivation & Relation to R-X17 and Euler's R-P18

Experiment `R-X17` established the co-evolving Adiabatic One-Wave Bridge across disjoint places on `Z_30` ($SO(8)$) and `Z_42` ($SO(12)$), while its cold Claude Opus 5.5 audit identified four open physical questions:
1. Removing the discrete matched `t = 34.0`, `K_ar >= 0.35` open-line spring-floor reset (`Guardrail #1`).
2. Determining whether eliminating that clamp resolves global open-line folding (`med_ae`, `Guardrail #2`) and achieves inferential bootstrap non-inferiority (`ci95_lo >= -0.05`, `Guardrail #4`).
3. Adding a matched post-hoc wave-fit control (`post_hoc`) on settled decoupled states (`Guardrail #10`).
4. Abolishing known site-to-site identity across the training set (`Guardrail #6`) via Euler's Panel C blind two-wave de-mixing shootout: can continuous variational `env_{ij}`-gated Foundation CLR (`dK/dt ≠ 0`) blind de-mix an exact `1:1` symmetric 50/50 union of two equally 100%-coherent waves (`galois11` and `mirror`), beating Euler's headline villain **`discrete_pool`** (frozen `K_wave` inside each round, passive CLR pooled between rounds), **`frozen`** (`K_wave ≡ 1.0`), and **`seed_only`** (rank-deficient `S = D - 1 = 7` local seed without Phase 2)?

---

## 2. Unified Zero-Clamp Living-Lattice Dynamics & Formal Proof Anchor

- **Formal anchor (`PROVEN (Lean 4)`):** `experiments/geometry_of_number/blind_wave_demix_proof/BlindWaveDemix.lean` (`13` verified declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pinned to Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).
- **Zero clamps on `[0, T_end]`:** Open-line CLR carries a gentle `0.002 * eta_k` background drift during cooling (`[0, 24.0]`) and begins its smooth full-mobility ramp (`0.002 -> 1.0`) at `T_k_ar_start = 26.0 > T_cool = 24.0` (`T_k_ar_span = 10.0`), with zero spring-floor resets or discrete clamps anywhere in the codebase.
- **Unified variational envelope-gated Free Coherence Capital:**
  $$F_{\rm wave}^{\rm gated} = \frac{1}{2} w_s w_{\rm gate}(t) \sum_{i \neq j} M_{ij}\,\mathrm{env}_{ij}(x, t)\,\bigl(K_{ij} c_{ij}(\Omega) - \Phi_r(K_{ij})\bigr)$$
  yielding exact variational `env`-gated Foundation CLR $\dot{K}_{ij} = \eta_K(t)\,\mathrm{env}_{ij}\,(R_0(K_{ij}) c_{ij} - 2 K_{ij} / r)$ (`gated_clr_zero_premature_starvation`, `gated_clr_dichotomy_any_pos_env`) and exact active-window `x`-gradients using `K_{ij} c_{ij} - \Phi_r(K_{ij})`.

---

## 3. Strictly Disjoint Seed Custody (`78` Fresh Production Worlds)

Strictly disjoint from ALL prior experiments `R-X11..R-X17` (`400001..1090010`), exploratory pilots, and R-J1 DEV calibration (`1190001..1190010`):
- **Gate 1 (`Z_30` + `Z_42` + `demix_Z30`, `n = 6`):** `1100001..1100003` (`Z_30` bridge + `demix_Z30`), `1100004..1100006` (`Z_42` bridge).
- **Gate 2 (`Z_30`, `35%` open / `25%` clock lies, `n = 24`):** `1100007..1100030`.
- **Gate 3 (`Z_30`, `15%` lies, `galois11` `n -> 11n+5 mod 30`, `n = 24`):** `1100031..1100054`.
- **Gate 4 (`Z_30`, `15%` lies, `mirror` `n -> 31 - n`, `n = 24`):** `1100055..1100078`.

---

## 4. Pre-Registered Primary Confirmatory Gates (`61` Literal Checks)

### Gate 1 — First Laws, Exact Variational Chain Rule, Mirror/Galois Identities & Autonomous Lyapunov (`31` Checks)
1. Exact spectral Fréchet gradients (`D=8`, `D=12`, `Omega=0`: rel error `<= 1e-8`).
2. Exact 4-symmetry gauge invariance (translation, dilation, `O(D)` rotation, permutation: `<= 1e-12`).
3. Exact active-window variational `env_{ij}(K_{ij} c_{ij} - \Phi_r(K_{ij}))` `x`-gradient with non-uniform `K_wave` at `t = 66.0` along three directions — centered dilation (`d_train`), held-only (`d_held`), AND shape-deforming training perturbation orthogonal to both translation and dilation (`d_shape`, directly testing the maintenance term `\Phi_r(K)`) — all `<= 1e-5`.
4. Exact ideal-crystal `mirror` `Ω ↦ -Ω` equivariance and symmetric origin zero gradient (`<= 1e-12`; ideal symmetric-objective identity), plus exact `galois11` (`Z_30`) and `galois5` (`Z_42`) rival crystal lock (`<= 1e-12`).
5. Zero-clamp co-evolving bridge autonomous audit on `Z_30` (`n = 3`) and `Z_42` (`n = 3`): `ortho <= 1e-11`, `det <= 1e-11`, `norm <= 1e-12`, `skew <= 1e-14`, `K_min > 0`, `work_auto == 0.0`, `balance_err <= 1e-4`, `min_dF_post >= -1e-6`, bit-exact `.npz` restore (`== 0.0`), full `[82, 102]` `dt -> dt/2 -> dt/4` RK2 convergence (`ratio <= 0.30`, `pred_agree >= 0.95`).
6. Blind de-mixing ODE (`run_blind_demix`, `live_single`) autonomous audit on `Z_30` (`n = 3`): `skew <= 1e-14`, `K_min > 0`, `work_auto == 0.0`, `balance_err <= 1e-4`, `min_dF_post >= -1e-6`, full `[28, 38]` RK2 convergence (`ratio <= 0.30`).

### Gate 2 — Zero-Clamp Heavy-Corruption Co-Evolution vs. Post-Hoc & Sham (`Z_30 35%`, `n = 24`, `10` Checks)
Arms: `decoupled`, `one_wave`, `post_hoc` (independent fixed-geometry carrier-only diagnostic on settled `decoupled` training sites with `K_wave === 1.0`, `T_end = 30.0`, `R_batch = 8`, zero co-evolution), `shuffled` (training-only permuted sham).
- Holm-4 Primary Paired Sign Tests (`n = 24`, exact `math.comb` + `10,000`-resample bootstrap 95% CI):
  1. `one_wave c_wave > shuffled c_wave` (`p_holm < 0.001`, `mean_diff >= 0.55`, `ci95_lo > 0`).
  2. `one_wave K_wave > shuffled K_wave` (`p_holm < 0.001`, `mean_diff >= 0.70`, `ci95_lo > 0`).
  3. `one_wave held_trans > shuffled held_trans` (`p_holm < 0.001`, `mean_diff >= 0.65`, `ci95_lo > 0`).
  4. `one_wave lam_err < decoupled lam_err` (`p_holm < 0.05`, `median_diff >= 0.005`, `ci95_lo > 0`).
- Floors & Inferential Non-Inferiority: `one_wave_c_wave >= 0.75`, `one_wave_K_wave >= 0.75`, `shuffled_K_wave <= 0.10`, `one_wave_held_trans >= 0.75`, `arch_held` (`mean >= decoupled - 0.05`, `arch_diff ci95_lo >= -0.08`, `mean >= 0.75`), `fin_held` (`mean >= decoupled - 0.05`, `fin_diff ci95_lo >= -0.05`, `mean >= 0.80`).
- Diagnostics: paired `one_wave vs decoupled` on `med_ae`, `mae`, `ord`; paired `one_wave vs post_hoc` on `held_trans`, `c_wave`; `x2q_held`, `q2x_held`, `lam_err vs shuffled`.

### Gates 3 & 4 — Euler × Riemann Panel C Blind 50/50 Two-Wave De-Mixing (`galois11` Gate 3, `mirror` Gate 4, `n = 24` Each, `10` Checks Each)
- **Setup:** Zero-clamp `decoupled` baseline (`baseline_R_batch = 16`, `15%` open/clock lies) recovers `(x, Q)` independently with zero cross-place interaction. Both `galois11` (`n -> 11n + 5 mod 30`) and `mirror` (`n -> 31 - n`) are exact bijective, fixed-point-free Galois affine involutions partitioning `Z_30` into `15` disjoint `2`-cycles (`galois_affine_involution_fpf_z30`). Pre-determine a strictly **hole-free, rival-invariant** partition from `(w, split_seed)` (zero dependence on `x_dec`):
  1. Sample a contiguous hole-free `S_seed = 7 = D - 1` seed block in canonical order (mapped via `w.perm`, rank-deficient in `R^8`).
  2. Sample `3` random intact `2`-cycles (`6` sites) from the `>= 8` rival `2`-cycles strictly disjoint from `seed_sites` as `held_sites`.
  Because `rmap[held] == held`, `rmap[train] == train` and `rmap[train] ∩ held == ∅` — guaranteeing **zero** held `Q`-vectors ever enter Phase 1 or Phase 2 on EITHER branch, with zero `dx = 2` gaps in `seed_sites` and zero periodic comb aliasing (`17` unseen new clash sites + `6` held sites = `23/30` unseen).
  - **Phase 1 (Strictly Seed-Only):** Local carrier lock on `seed_sites` ONLY, deriving step scale exclusively from `x_seed` (`median(diff(sort(x_seed)))`; bit-exact `0.0` dependence on new or held sites) -> shared `Omega_1`.
  - **Phase 2:** Uniform-observer exact `1:1` symmetric union `P_0 ∪ P_1` on ALL `24` non-held sites (`48` candidates: `24` from `P_0`, `24` from `P_1`, randomized slot order, uniform `K_wave(0) ≡ 1.0`, zero branch labels, observable `x_i ≠ x_j` mask only).
  - **Arms:** `live_single` (primary main arm: single-pass continuous variational `env`-gated CLR), `live_pool` (2-round diagnostic), `discrete_pool` (headline villain: frozen `K_wave` inside round, passive CLR pooled between rounds), `frozen` (`K_wave ≡ 1.0`), `seed_only` (`Omega_1` evaluated directly with zero Phase 2).
- **Gate 3 (`galois11`, `SO(7) -> SO(8)` lift) Primary Holm-4 + Floors:**
  1. `live_single new_auc > discrete_pool new_auc` (`p_holm < 0.01`, `mean_diff >= 0.12`, `ci95_lo > 0`).
  2. `live_single cliff_margin > frozen cliff_margin` (`p_holm < 0.001`, `mean_diff >= 0.30`, `ci95_lo > 0`).
  3. `live_single new_auc > seed_only new_auc` (`p_holm < 0.001`, `mean_diff >= 0.30`, `ci95_lo > 0`).
  4. `live_single held_trans > seed_only held_trans` (`p_holm < 0.001`, `mean_diff >= 0.45`, `ci95_lo > 0`).
  5. Floors: `live_new_auc >= 0.75`, `live_new_pa >= 0.80`, `live_ht >= 0.60`, `seed_only_ht <= 0.35` (confirming `SO(7)` rank deficiency), `frozen_t1_cliff <= 0.10`, and `live_single` beats `discrete_pool` by `>= +0.15` on mean `held_trans` and `frozen` by `>= +0.04` on mean `new_auc`.
- **Gate 4 (`mirror`, `SO(7) -> SO(8)` lift) Primary Holm-4 + Floors:**
  1. `live_single cliff_margin > discrete_pool cliff_margin` (`p_holm < 0.01`, `mean_diff >= 0.35`, `ci95_lo > 0`).
  2. `live_single held_trans > discrete_pool held_trans` (`p_holm < 0.01`, `mean_diff >= 0.25`, `ci95_lo > 0`).
  3. `live_single held_trans > frozen held_trans` (`p_holm < 0.001`, `mean_diff >= 0.35`, `ci95_lo > 0`).
  4. `live_single held_trans > seed_only held_trans` (`p_holm < 0.001`, `mean_diff >= 0.45`, `ci95_lo > 0`).
  5. Floors: `live_new_auc >= 0.88`, `live_new_pa >= 0.88`, `live_ht >= 0.80`, `live_t1_cliff >= 0.45`, `frozen_t1_cliff <= 0.10`, and `seed_only_ht <= 0.35` (confirming `SO(7)` rank deficiency).

---

## 5. Epistemic Scope Boundaries
- No claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula.
- Gate 1 verifies exact continuous-time gradients, autonomous Lyapunov balance, and second-order RK2 convergence on sampled worlds; Lean 4 proofs establish the stated analytical theorems under their explicit hypotheses.
- Gates 3 & 4 establish blind 50/50 cross-place de-mixing from a rank-deficient (`S = D - 1 = 7`) local Phase-1 seed; zero-seed (`S = 0`) multi-plane `SO(8)` mirror spontaneous symmetry breaking remains an honest documented negative due to Cartan-plane sign chimeras.
