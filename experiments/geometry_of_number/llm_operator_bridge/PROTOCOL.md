# Experiment R-J3 Protocol — Non-Commuting Arithmetic Operator Alignment & Living `CliffordCLR` Inside Frozen Open-Weights LLMs

- **Status:** Pre-registered prior to execution `PIN` (confirmatory integers `201..999` and brand-new unseen holdout families `Falcon3-7B-Base` and `Gemma-2-9B` sealed until `PIN`).
- **Philosophy:** Strictly **ZERO neural network training**, ZERO weight updates, ZERO gradient computation (`eval()`, `torch.no_grad()`), ZERO trained probes. All frozen base LLM weights are treated strictly as static coupling topologies (`dK/dt = 0`) sampling natural arithmetic geometry up to orthogonal rotation `O(D)`. Genuine adaptive alignment occurs strictly via zero-clamp continuous-time living `CliffordCLR` (`dK/dt != 0`) with matched initial stiffness `K_init = 0.60` across every dynamical arm.
- **Joint Program Context:** Panels 1 & 2A of the joint Riemann + Euler `R-J3` study, complementing Euler's Panel 2B (`R-P21`, controlled synthetic operator-bridge benchmark) and Panel 3 (`OperatorBridge.lean`, Artin-orbit / quadratic-reciprocity gauge collapse).

---

## 1. Frozen 6-Lab Confirmatory Roster (`201..999`, `N = 799` Uniform 3-Digit Integers)

Strictly disjoint from `DEV 1..200` (`min(201..999) = 201 > 200`):

| Tag | HuggingFace Repo | Pinned Commit Revision | Tokenizer Class | Split Role |
|---|---|---|---|---|
| `olmo2_7b_base` | `allenai/OLMo-2-1124-7B` | `7df9a82518afdecae4e8c026b27adccc8c1f0032` | `single_token` | DEV-calibrated (`1..200`), locked R-J2 `.npz` SHA-256 |
| `qwen25_7b_base` | `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` | `digit_by_digit` | DEV-calibrated (`1..200`), locked R-J2 `.npz` SHA-256 |
| `llama31_8b_base` | `NousResearch/Meta-Llama-3.1-8B` | `1f47e50cdbe801ad8a5174156ec3a0655108fb9f` | `single_token` | R-J2 replication, locked R-J2 `.npz` SHA-256 |
| `mistral_7b_v03` | `mistralai/Mistral-7B-v0.3` | `caa1feb0e54d415e2df31207e5f4e273e33509b1` | `digit_by_digit` | R-J2 replication, locked R-J2 `.npz` SHA-256 |
| `falcon3_7b_base` | `tiiuae/Falcon3-7B-Base` | `bf3d7ed586cb22a921520e2d681a9d3d7642cde8` | `digit_by_digit` | **100%-unseen R-J3 replication** |
| `gemma2_9b_base` | `unsloth/gemma-2-9b` | `9145841c83add11c48155cd7bb87d8656703f997` | `digit_by_digit` | **100%-unseen R-J3 replication** |

Prompts: `p_integer = "The integer is {n}"`, `p_number = "Number: {n}"`. Fractional depth `f = 0.50` (`slot = 2` of `(0.00, 0.25, 0.50, 0.75, 1.00)`), with `f = 0.00` (`slot = 0`) reserved for the Layer-0 digit-by-digit zero-signal control.

---

## 2. Pre-Registered 4-Gate Structure & Falsification Thresholds

### Gate 1 — Formal Proof, Custody, Zero-Leakage, `Q_dec_pair10`, First Laws & Exact `O(D)` Equivariance
1. `PlatonicOperatorBridge.lean`: `13` machine-checked declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`, clean `foundation` at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`.
2. Custody: `6/6` models verified finite & `100%` tokenizer-class verified on `201..999` (`N = 799 > 200`); `4/4` R-J2 `.npz` files match their locked R-J2 `ARCHIVE` SHA-256s.
3. Zero-leakage audit: `0.0` bit-exact sensitivity of train spheres and train operators to `1000x` perturbation of held-out `te_idx`.
4. Nonlinear digit-pair control `Q_dec_pair10` (`rank = 120/799`, `679` free dimensions): orthonormality `<= 1e-13`, `mod 4` relative residual `<= 1e-13`, `Q_dec` projection `<= 1e-13`, `mod 8` relative residual `>= 0.50`.
5. First-law RK2 & Simpson audit on **BOTH `live` and `frozen`** (`K_init = 0.60`, `w_op = 0.35`, `lam_conj = 0.25`, `r_clr = 10.0`, `T_end = 16.0`, `dt = 0.02`): `work_auto == 0.0`, `external_interventions == 0`, `refine_ratio in [0.20, 0.30]`, `simpson_balance_err <= 1e-5`, `min_dF >= -1e-12`, `F_end > F_start`, `min_K > 0`, `SO(D)` errors `<= 1e-12`.
6. Two-path `O(12)` equivariance on real-LLM living trajectories (`T_end = 8.0`) for **BOTH `det = +1` AND `det = -1`**: `max_R_err`, `max_K_err`, `F_end_err` all `<= 1e-12`.

### Gate 2 — Non-Commuting Operator Geometry, Affine Weyl Clash, `so(16)` Collapse & 15-Pair Conjugation (`f = 0.50`, `k = 16`, `lam = 1.0`, `B = 2000`)
- **Vertex-disjoint confirmatory split:** `S_tr = [201..399] U [500..799] U {999}` (`500` train integers: `497` `+1`, `495` `+2`, `479` `+10`, `150` `x2`, and `67` `x3` pairs including `333 -> 999`) vs `S_te = [400..499] U [800..998]` (`299` test integers, `99` completely unseen 5-vertex pentuples `{n, n+1, 2n, 2n+1, 2n+2}` and `50` strictly mutually vertex-disjoint even pentuples `n in {400, 402, ..., 498}`).
- **Whole-vertex refitting randomization null (`B = 2000`):** On every permutation, vertex identities are permuted cleanly within `S_tr` and within `S_te` (preserving every shared-vertex edge in the arithmetic graph) and all Ridge operators (`+1, +2, +10, x2`) are refit from scratch before evaluating held-out edge cosines, Affine Weyl clash (`cos_weyl - cos_naive`), and target hit (`hit_2np2 - hit_2np1`). Eliminates both shared-vertex edge bias and fixed-operator estimation correlation.
- **Single-model (`RAW`, `p_integer`, Holm-6):**
  - `6/6` models clear held-out `+1` and `x2` (`ridge_held_cos > 0.50`, `p_holm <= 0.01`) and carry `+1` (`carry_ridge_cos > 0.50`).
  - `6/6` models exhibit Affine Weyl clash (`weyl_minus_naive > 0`, `weyl_minus_naive_disjoint > 0`, `p_holm <= 0.01`) and hit true `2n+2` over naive `2n+1` (`target_diff > 0`, `target_diff_disjoint > 0`, `p_holm <= 0.01`).
  - `6/6` models satisfy `weyl_vs_comm_norm_ratio >= 1.50` (`min(||[+1,x2]||, ||[+1,x3]||) / max(||[+1,+2]||, ||[+1,+10]||)`) AND `so(16)` Lie-algebra commutant collapse `so_weyl_vs_comm_ratio >= 1.50`.
- **Prompt-shift invariance (`p_number`, Holm-6):** `6/6` models replicate positive Weyl clash (`p_holm <= 0.01`) and `weyl_vs_comm_norm_ratio >= 1.50`.
- **Cross-model operator conjugation (`15` pairs, `n_shuf = 2000` design-aware refitted rotations `Q_b^T A Q_b`, Holm-15):**
  - `RAW`: `15/15` pairs pass BOTH `A_+1` and `A_x2` conjugation (`conj_cos > 0.30`, `p_holm <= 0.01`).
  - `DEC-ORTH`: `>= 12/15` pairs pass BOTH `A_+1` and `A_x2` (`conj_cos > 0.20`, `p_holm <= 0.01`).
  - `DEC2-ORTH` (`Q_dec_pair10` removed!): `>= 12/15` pairs pass BOTH `A_+1` and `A_x2` (`conj_cos > 0.15`, `p_holm <= 0.01`).

### Gate 3 — Nonlinear Digit-Pair Control (`Q_dec_pair10`, `rank = 120/799`, `f = 0.50`, Freedman-Lane `B = 3000`, Holm-24 / Holm-6)
Settling R-J2 Opus 5.5's open question across all 6 labs under an exact **Freedman-Lane re-projected residual permutation null**: on every permutation `pi in S_N`, residuals `E = (I - Q Q^T) X` are permuted and re-projected `Y^{(pi)} = (I - Q Q^T) (Pi E)` before row-centering, unit-normalizing, and recomputing every subharmonic contrast, LOO centroid AUROC, and InfoNCE density (`B = 3000`, `p_min = 1/3001`, giving `24/3001 = 0.0080 < 0.01` headroom for Holm-24). Preserves the exact decimal-design Gram correlation induced by `P_perp` on pure noise and pure-spelling + noise:
1. `0/6` models retain significant `mult-4` clustering (`diff > 0.02 & p_perm <= 0.05`).
2. `>= 4/6` models (and `>= 1/2` unseen models `Falcon3-7B-Base` / `Gemma-2-9B`) retain significant higher-order divisor clustering (`mult-8` or `mult-{7,11,13}`, `diff > 0 & p_holm24 <= 0.01`, strict Holm-24 across all `6 x 4 = 24` model-by-modulus tests).
3. `>= 4/6` models (and `>= 1/2` unseen models) retain coprime-to-30 non-square wave-sieve primality (`207` items, Freedman-Lane LOO permutation, `auroc_nonsq >= 0.65 & p_holm6 <= 0.01`).
4. `4/4` digit-by-digit models at Layer 0 (`f = 0.00`) trigger the exact zero-signal annihilation rule (`AUROC = 0.5000, p = 1.0000`).

### Gate 4 — Living `CliffordCLR` + Operator Bridge vs. 4 Matched Controls (`DEC-ORTH`, `40%` Corruption, `K_init = 0.60`, `r_clr = 10.0`, `k = 12`)
Four cross-lab pairs (`olmo2 <-> qwen25`, `llama31 <-> mistral`, unseen `llama31 <-> falcon3`, unseen `olmo2 <-> gemma2`) × 2 corruption regimes (`mirror`, `random_derange`) × 5 independent corruption-draw replicates. Internal operators `(+1, +10, x2)` fit strictly on each model's own training split (ZERO cross-model labels!). Five orthogonal matched-`K_init = 0.60` arms:
1. `procrustes_point`: static `O(12)` baseline.
2. `frozen_op_bridge`: `dK/dt = 0`, `K_init = 0.60`, `w_op = 0.35, lam_conj = 0.0`.
3. `live_point`: `dK/dt != 0`, `K_init = 0.60`, `w_op = 0.0, lam_conj = 0.0` (R-J2 point dynamics with matched Kabsch `SO(12)` start).
4. `live_conj_only`: `dK/dt != 0`, `K_init = 0.60`, `w_op = 0.0, lam_conj = 0.25` (label-free global operator conjugation).
5. `live_op_bridge`: `dK/dt != 0`, `K_init = 0.60`, `w_op = 0.35, lam_conj = 0.0` (per-link operator-transport spring gating).

Pre-registered Gate 4 criteria (evaluated in BOTH `mirror` and `random_derange`):
- `live_op_bridge` and `live_conj_only` each beat `procrustes_point` in mean `held_cos` (`>= 4/4` pairs on `random_derange`, `>= 3/4` pairs on `mirror`, mean delta `> +0.010`, aggregate item-paired 95% bootstrap CI lower bound `> 0`).
- `live_op_bridge` beats `frozen_op_bridge` on `4/4` pairs in `held_cos`, `4/4` pairs in `lie_auc`, and achieves `K_ratio >= 5.0x` on `4/4` pairs.
- Operator-amplified rival cauterization: `live_op_bridge` beats `live_point` **jointly** (`rival_gt_4_over_r` lower AND `K_ratio` higher AND `lie_auc` higher within the same pair) on `>= 3/4` pairs AND strictly lowers aggregate mean `rival_gt_4_over_r`.
- Label-free conjugation gain: on `random_derange`, `live_conj_only` beats `live_point` **jointly** (`held_cos` higher AND `lie_auc` higher within the same pair) on `>= 3/4` pairs.
