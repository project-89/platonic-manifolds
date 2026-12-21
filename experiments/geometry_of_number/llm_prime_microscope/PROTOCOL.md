# Experiment R-J2 Pre-Registered Protocol — The Platonic Prime Microscope

**Track:** Platonic Manifolds — Geometry of Number (`research/faithful-gauge-coherence-capital`)  
**Directory:** `experiments/geometry_of_number/llm_prime_microscope/`  
**Formal Companion:** `experiments/geometry_of_number/llm_prime_microscope_proof/PlatonicPrimeMicroscope.lean` (`12` public theorems, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`, directly importing `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).

---

## 1. Scientific Question & Standing Philosophy

**No Neural Networks Trained · All Physics, Math & Geometry.**  
We treat four frozen, independently trained open-weights 7B–8B language models strictly as **static observational snapshots** (`eval()`, `torch.no_grad()`, zero weight updates, zero trained MLP probes, zero backpropagation), pinned to exact HuggingFace snapshot revisions:
- `allenai/OLMo-2-1124-7B` (`7df9a82518afdecae4e8c026b27adccc8c1f0032`, verified 100% single-token on `201..999`, DEV-calibrated)
- `Qwen/Qwen2.5-7B` (`d149729398750b98c0af14eb82c78cfe92750796`, verified 100% digit-by-digit on `201..999`, DEV-calibrated)
- `NousResearch/Meta-Llama-3.1-8B` (`1f47e50cdbe801ad8a5174156ec3a0655108fb9f`, verified 100% single-token on `201..999`, 100% unseen replication family)
- `mistralai/Mistral-7B-v0.3` (`caa1feb0e54d415e2df31207e5f4e273e33509b1`, verified 100% digit-by-digit on `201..999`, 100% unseen replication family)

We probe them on the strictly sealed, unseen 3-digit integer set `201..999` (`N = 799`, zero overlap with DEV `1..200`) across four pre-registered gates:

1. **Gate 1 (First Laws & Zero-Leakage Custody):** Exact linear confound annihilation ($Q_{\mathrm{dec}}^T X^\perp = 0$ prior to unit normalization), Layer-0 digit-by-digit annihilation (`rel_norm <= 1e-5`), exact `0.0` held-out perturbation isolation under train-only `Q_dec` + PCA fitting, exact $O(D)$ Gram invariance, and four real-LLM zero-clamp living `CliffordCLR` ODE autonomous Lyapunov balance & two-sided RK2 second-order convergence audits (`refine_ratio ∈ [0.20, 0.30]`, `T_end = 16.0` from an independent random start on the exact corrupted training pair; `work_auto == 0.0` is an autonomous-mode structural certification verified by zero clamp/switch interventions).
2. **Gate 2 (Universal Cross-Model Platonic Number Manifold):** Across ALL `6` unordered pairs of the four pinned 7B–8B base model families, does rigid $O(16)$ Procrustes rotation align the `399` strictly held-out unseen 3-digit integers at pre-registered half-depth (`f = 0.50`) — both RAW and after strictly train-only linear `Q_dec` removal (rank `37` for constant token length, logged per model/prompt in `raw_results.json`), rising over Layer-0 embeddings on all `4/4` cross-tokenizer pairs, and holding across two distinct neutral prompt templates (`"The integer is {n}"` vs. `"Number: {n}"`)?
   - **Primary Gate 2 statistical calibration:** Exact design-aware `n_shuf = 9999` training-pairing Procrustes permutation randomization (`p_shuf_perm`, Holm-adjusted within each family of `6`, `6`, `4`), accounting for the fixed panel, shared retrieval gallery, and rotation refitting. Paired item-level sign tests, Wilcoxon tests, and bootstrap CIs are reported alongside strictly as conditional item-level diagnostics given the fixed split and fitted maps (including cross-tokenizer emergence `d=0.50` vs. `d=0.00`).
3. **Gate 3 (Transductive Subharmonic Multiple Clustering & Coprime-to-30 Prime-vs-Composite Architecture):**
   - **Gate 3A — Full-panel (`N = 799`) transductive subharmonic multiple clustering:** On all `799` integers (`201..999`) after full-panel linear `DEC-ORTH` projection (rank `37` for constant token length) and unit normalization, tests `mult-4, 7, 8, 11, 12, 13` clustering via `n_perm = 4999` Monte Carlo permutations of the divisor-membership mask (testing mask exchangeability conditional on the measured geometry).
   - **Gate 3B — Coprime-to-30 (`N = 212`: `122` primes vs. `90` composites = `5` squares `{289, 361, 529, 841, 961}` + `85` non-square composites; strictly non-square panel `N = 207`: `122` primes vs. `85` non-square composites) prime-vs-composite separation & Boltzmann InfoNCE isolation:** After linear `DEC-ORTH` (`rank = 37`) and extended `DEC+POLY+DIFF` (`rank = 41`, adding digit cross-products and $\log n$, which also spans $n^2$), tests:
     - `auroc_all` (all `212` coprime-to-30 items) and `auroc_nonsq` (strictly the `207` non-square items, excluding all `5` squares from BOTH centroids and evaluation), calibrated via **exact full-recomputation leave-one-out centroid label-permutation tests (`n_perm = 9999`)**;
     - Boltzmann InfoNCE prime isolation (`mean(dens_c) - mean(dens_p)`), calibrated via an exact `n_perm = 9999` label-permutation randomization test;
     - **Pre-registered zero-signal rule:** Whenever `||(I - Q Q^T) X||_F / ||X||_F <= 1e-10` (such as digit-by-digit Layer-0 embeddings whose final token lies inside `span(Q_dec)`), the representation is explicitly zeroed (`zero_signal_annihilated = True`) and assigned tied chance scores (`auroc = 0.5`, `p = 1.0`) so IEEE-754 floating-point roundoff is never normalized or ranked.
4. **Gate 4 (Zero-Clamp Living `CliffordCLR` `dK/dt ≠ 0` vs. Static Procrustes & Discrete Thresholding under `40%` Structured Mirror-Rival Corruption):** Across `olmo_qwen` and unseen `llama_mistral` in both RAW (`r = 10.0`, threshold `4/r = 0.40`) and `DEC-ORTH` (`r = 12.0`, threshold `4/r = 0.333`), `40%` (`160/400`) of training targets are replaced by order-reversed mirror partners (`ZB_cor[i] = ZB_tr[M - 1 - i]`, creating a deterministic non-random rival pairing including duplicate target rows whenever site `i` is corrupted while `M - 1 - i` is uncorrupted):
   - Primary paired held-out `cos` and `top-1` comparisons against static `procrustes_closed` (`dK/dt = 0`) use conditional item-level exact sign tests and bootstrap CIs (explicitly scoped to the fixed `400/399` split, fitted alignment, and primary corruption draw — not extrapolated as unconditional intervals over new splits or model families).
   - Spring-weight `lie_auc` vs. `discrete` thresholding uses **mirror-pair-clustered paired bootstrap resampling** (`200` disjoint mirror pairs `(i, M - 1 - i)` resampled together).
   - **Companion diagnostics:** Continuous alignment `align_lie_auc` (`c_tr = <u_{A,i} R_fin, u_{B,i}>`) is reported across ALL four arms (`live`, `frozen`, `discrete`, `procrustes_closed`) alongside spring `lie_auc`, AND a `5`-replicate independent-corruption refitting audit (`corruption_replicates`) refits `live`, `discrete`, and `procrustes_closed` across `5` independent `40%` corruption seeds to quantify cross-draw refitting stability.

---

## 2. Locked Parameters, Split Hygiene & Zero-Leakage Guarantee

- **Sealed Confirmatory Integers:** `201..999` (`799` uniform 3-digit integers; DEV `1..200` strictly excluded).
- **Fixed Half-Depth Selection:** `f = 0.50` (`L16` for 32-layer `OLMo-2`/`Llama-3.1`/`Mistral`; `L14` for 28-layer `Qwen2.5`). Five fixed depths `f ∈ {0.00, 0.25, 0.50, 0.75, 1.00}` extracted via zero-padding exact-length batching (`bfloat16` forward pass, stored lossless `float32`).
- **Fixed Single Clean Split:** `PRIMARY_SPLIT_SEED = 20260201` partitions `201..999` into `400` training and `399` held-out integers. All train/test confound regressions (`Q_dec`), top-$k$ Gram PCA embeddings, rotations, and living-lattice flows fit exclusively on `tr_idx` (`0.0` bit-exact sensitivity to perturbing `te_idx`).
- **Living `CliffordCLR` Autonomous Flow (`physics.py`):**
  $$F(R, K) = \frac{1}{M}\sum_{i=1}^M \big(K_i \langle u_{A,i} R, u_{B,i} \rangle - \Phi_r(K_i)\big), \qquad \dot{R} = \eta_R R \xi_{\mathrm{grad}}, \qquad \dot{K}_i = \eta_K \big(c_i R_0(K_i) - \frac{2 K_i}{r}\big)$$
  evaluated numerically via the locked Foundation quadrature + small-argument series law (`eta_R = 2.5`, `eta_K = 0.8`, `T_end = 32.0`, `dt = 0.02`, `K_0 = 0.6`, label-free $F_{\mathrm{end}}$ selection across both $O(D)$ orientations × 2 starts).

---

## 3. Exact Pre-Registered Pass/Fail Criteria (`73` Literal Checks across `4` Gates)

- **Gate 1 (`26` checks):** Domain custody (`201..999`, `0` DEV overlap, finite), linear confound annihilation (`<= 1e-11`), digit-by-digit Layer-0 zero leak (`<= 1e-5`), train-only perturbation isolation (`0.0`), Procrustes ortho & Gram invariance (`<= 1e-12`), `4` ODE audits all finite, and `4` real-LLM living ODE first-law audits × `5` checks (`work_auto == 0.0 ∧ external_interventions == 0`, `ortho/det <= 1e-12`, `min_K > 0`, `balance_err <= 1e-5 ∧ min_dF >= -1e-9`, two-sided `0.20 <= refine_ratio <= 0.30`).
- **Gate 2 (`20` checks):** `6` RAW pairs (`p_shuf_perm_holm < 0.001`, `CI95_lo > 0`, `cos >= 0.45`), `6` DEC-ORTH pairs (`p_shuf_perm_holm < 0.001`, `CI95_lo > 0`, `cos >= 0.20`, `top5 >= 0.10`), `4` cross-tokenizer emergence checks (`d=0.50 > d=0.00` by `>= 0.35`, conditional `p_holm < 0.001`, and `d=0.50` passes `p_shuf_perm_holm < 0.001`), `4` prompt-invariance checks (`cos >= 0.50`, `p_shuf_perm_holm < 0.001`).
- **Gate 3 (`11` checks):** `Qwen2.5-7B` full-panel `mult-7` (`>= 0.15`, `p_holm < 0.01`), `mult-11` (`>= 0.10`, `p_holm < 0.01`), `mult-13` (`>= 0.03`, `p_holm < 0.05`); `Qwen2.5-7B` coprime-to-30 `DEC AUROC >= 0.80` (`p_perm_holm < 0.001`), strictly non-square `EXT AUROC >= 0.80` (`p_perm_holm < 0.001`), emergence over annihilated/evaluated L0 (`>= +0.25`), prime InfoNCE isolation (`c - p > 0`, `p_perm < 0.01`), `"Number: {n}"` transfer (`AUROC >= 0.65`, `p_perm_holm < 0.001`); universal `all4 mult-4` & `all4 mult-8` (`diff > 0`, `p_holm < 0.01`); at least one unseen family (`Llama-3.1` or `Mistral`) replicating `mult-7/11/13` (`diff >= 0.02`, `p_holm < 0.01` across the 6 unseen tests).
- **Gate 4 (`16` checks):** `4` primary conditions (`olmo_qwen` & `llama_mistral` × `{RAW, DEC}`) × `4` checks: `live` beats `procrustes_closed` on `cos` (conditional `p_holm < 0.001`, `CI95_lo > 0`, `mean_diff >= 0.02`), `live` beats `procrustes_closed` on `top-1` (conditional `p_holm < 0.05`, `mean_diff > 0`), `live` spring separation (`lie_auc >= 0.85` RAW / `>= 0.75` DEC, `K_ratio >= 3.0`), `live` beats `discrete` on `lie_auc` (mirror-pair-clustered bootstrap `auc_diff > 0`, `CI95_lo > 0`).

---

## 4. Explicit Epistemic Boundaries & Non-Claims

1. Finding shared $O(D)$ structure or prime/composite geometry surviving linear confound projection inside frozen LLMs does **not** prove how any model solves general arithmetic, nor does it establish any theorem about the Prime Number Theorem, the Riemann Hypothesis, or nontrivial zeros of $\zeta(s)$.
2. Linear decimal-basis orthogonalization (`Q_dec`, rank `37`; `Q_ext`, rank `41`) annihilates exact **linear** covariance prior to row unit-normalization. Row unit-normalization onto the sphere can reintroduce small weighted/nonlinear correlations (logged in `gate1.post_unit_max_confound_proj`), and linear projection does **not** exclude nonlinear functions of decimal digits (e.g. `n mod 4` and `n mod 8` are nonlinear functions of digits) or nonlinear corpus-frequency / cultural salience effects. All Gate 3 claims are strictly scoped to geometric structure surviving the specified linear projection on the fixed `201..999` panel.
3. Gate 2 cross-tokenizer emergence and Gate 4 primary held-out sign tests/bootstrap CIs are conditional on the fixed `400/399` split, fitted rotations, and single primary corruption draw; cross-draw refitting stability is probed separately by the `5`-replicate `corruption_replicates` audit, and neither supports unconditional generalization claims to arbitrary new model families.
4. Lean 4 proofs (`12` theorems) establish exact algebraic identities, linear confound annihilation, and conditional continuous-time living-lattice laws; they do **not** formally prove empirical behavior of any neural-network checkpoint.
5. No post-hoc threshold adjustment or re-running on spent confirmatory integers `201..999` is permitted after `PIN`.
