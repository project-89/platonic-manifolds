# M3D-18 · Reciprocal Cross-Modal Living Molecule↔Environment Coupled-Oscillator Lattice

**HYPOTHESIS · 17 December 2026 · local preregistration (Path 2)**

[M3D-16](LIVING3D_RESULTS.md) and [M3D-17](SCHUR3D_RESULTS.md) closed isolated autonomous single-molecule readout tuning on the locked 1,011-drug cohort: without an external environment to give adaptation a direction, internal living dynamics (`dK/dt ≠ 0`) reorganized pair weights yet tied its frozen-rank comparator identically (`994/3,033` Qwen Top-10 hits).

Here we test **Path 2**: whether **genuine reciprocal cross-modal living coupling (`dK/dt ≠ 0`, `dL/dt ≠ 0`)** between a molecular coupled-oscillator sheet (`U`, `K`) and an external reference-only environment sheet (`V`, `L`) — driven by a single gauge-invariant coupled free coherence capital functional with **zero neural networks and zero backpropagation** — produces genuine **cross-modal transfer** to unseen held-out molecules (`te`, chemistry only at test time!) that defeats one-way forcing, frozen-bond plasticity, global gain scaling, trajectory-level frozen-rank sharpening, correspondence shams, and matched static kernel/linear estimators.

**PRELIMINARY / EXPLORATORY** is the epistemic ceiling for empirical endpoints on the previously studied 1,011-drug cohort (`5` multi-ring-scaffold- & cluster-disjoint folds × `3` draws, `N = 768` references, `469` intact structure groups). `PROVEN (Lean 4)` applies strictly to the mathematical companion theorems in `lean/ReciprocalLattice.lean` under their stated premises. Outcome-blind reference-only physics pilots verified stability and discretization resolution on fold 0 draw 0 (`tr` only) with zero held-out target or label evaluation. Lock this protocol prior to code execution.

---

## 1. Two-Sheet Coupled Living Lattice Architecture (Strictly on `tr`)

For each locked split `(tr, te)` (`N = 768` references, held-out `te` strictly excluded from reference adaptation):

### 1.1 Molecular Sheet Initialization (`U_0, K^0, λ_U`)
- Construct the exact historical `e7c` symmetric degree-normalized top-25 reference graph `K^0` and directed self-excluded insertion rows `cross` (`representations.kernel(matrices, "e7c", tr, te)` → `representations.blocks(dense)`).
- Initialize `U_0 = bath.Z_anchors ∈ (S^{255})^N` from the exact locked `solve_coherence_capital_lohe(K^0, dim=256, p=0.5, steps=400, seed=seed, Z_init=init)` (preserving `bath.Z_anchors` rather than reinserted `z2d`).
- Freeze the molecular nematic crowding coefficient from `U_0`:
  $$\lambda_U = \frac{\langle K^0, G_{U_0}\rangle}{\|G_{U_0}\|_F^2}, \qquad G_U = U U^\top,$$
  preserving the initial tangent field of the `p = 1/2` Coherence Capital bath while yielding one fixed, explicitly differentiable free-capital functional.

### 1.2 External Environment Sheet Initializations (`V_0, L^0, λ_V` — Strictly `tr` Only)
1. **Environment Q (Language — reference Qwen2.5-1.5B L14 ONLY; zero ATC labels, zero ZeroNN):**
   - Center `targets["qwen"][tr]`, compute reference-only SVD, take top `D_V = 256` axes, and row-L2-normalize to `V_0 ∈ (S^{255})^N`.
   - Build `L^0` from top-25 off-diagonal similarities `(1 + V_0 V_0ᵀ) / 2` using the exact same max-union symmetrization and symmetric degree normalization as `e7c`.
2. **Environment P (Pharmacology — reference 27D one-hot ATC-2 ONLY; zero language vectors):**
   - Set `v_i(0) = e_{y_i} ∈ S^{26}` (`D_V = 27` exact one-hot class indicators on `tr`).
   - Set `L^0_{ij} = 1 / (n_{y_i} - 1)` for `i ≠ j` with `y_i = y_j`, and `0` otherwise (singleton reference classes keep their oscillators with zero internal environmental edges; record singleton counts).
3. For both environments, freeze $\lambda_V = \langle L^0, G_{V_0}\rangle / \|G_{V_0}\|_F^2$.

### 1.3 Weighted-Amplitude Bulk CLR (`dK/dt ≠ 0`, `dL/dt ≠ 0`)
To place small degree-normalized graph couplings cleanly in the active nonlinear Bessel regime while preserving exact initial coupling matrices and fixed supports, factor each supported undirected edge `e = {i, j}` as:
$$a_e = K^0_e / 2, \quad x_e(0) = 2, \quad K_e(t) = a_e x_e(t),$$
$$b_e = L^0_e / 2, \quad y_e(0) = 2, \quad L_e(t) = b_e y_e(t),$$
evolving the dimensionless bond amplitudes under Foundation's bulk Bessel CLR (`R(x) = I_1(x)/I_0(x)`):
$$\dot x_e = \eta\left[R(x_e)\,G_{U,e} - \frac{2 x_e}{r}\right], \qquad \dot y_e = \eta\left[R(y_e)\,G_{V,e} - \frac{2 y_e}{r}\right],$$
so $\dot K_e = a_e \dot x_e$ and $\dot L_e = b_e \dot y_e$ with fixed supports (`E_U`, `E_V`). This is an explicit envelope-weighted extension of Foundation's `clrDrift`.

### 1.4 Coupled Free Coherence Capital & Gauge-Invariant Cross-Coherence
Counting each undirected edge once with Foundation's maintenance primitive $M_r(x) = \int_1^x \frac{2s}{r R(s)}\,ds$ and centering projector $H = I_N - \frac{1}{N}\mathbf{1}\mathbf{1}^\top$:
$$F_U(U, x) = \sum_{e \in E_U} a_e\,[x_e G_{U,e} - M_r(x_e)] - \frac{\lambda_U}{4}\|G_U\|_F^2,$$
$$F_V(V, y) = \sum_{e \in E_V} b_e\,[y_e G_{V,e} - M_r(y_e)] - \frac{\lambda_V}{4}\|G_V\|_F^2,$$
$$C_\times(U, V) = \frac{\beta}{2}\,\|(HU)^\top (HV)\|_F^2 = \frac{\beta}{2}\,\langle H G_U H,\; H G_V H \rangle, \qquad F = F_U + F_V + C_\times.$$
Lock the crowding-safe coupling scale $\beta = \rho \sqrt{\lambda_U \lambda_V}$ with $\rho = 0.5$, guaranteeing $C_\times \le \frac{\rho}{4}(\lambda_U \|G_U\|_F^2 + \lambda_V \|G_V\|_F^2)$ so at least half of the original quadratic crowding penalty is preserved unconditionally.

With reciprocal tangent-projected fields:
$$A_U = K U - \lambda_U U(U^\top U) + \beta (HV)((HV)^\top HU), \qquad \dot U = \mu_U \Pi_U(A_U),$$
$$A_V = L V - \lambda_V V(V^\top V) + \beta (HU)((HU)^\top HV), \qquad \dot V = \mu_V \Pi_V(A_V),$$
the continuous-time free-capital balance satisfies $\dot F \ge 0$ identically.

**Locked Physical Constants (outcome-blind):** `r = 16.0`, `η = 1.0`, `μ_U = μ_V = 1.0`, `ρ = 0.5`, `x(0) = y(0) = 2.0`, physical horizon `T = 4.0`, `steps = 32` simultaneous projected midpoint steps (`64` steps on pilot refinement split `f0d0`), Float64.

### 1.5 Convexity-Certified Discrete Ascent & External Work Accounting
Because $M_r'(x) = 2x / (r R(x))$ is strictly increasing (`SettledLattice.clrCostSlope_strictMonoOn`), convexity yields the exact step-wise lower bound:
$$D_{\text{lower}}(S, S_+) = (B_+ - B) - \sum_{e \in E_U} a_e M_r'(x_{e,+})(x_{e,+} - x_e) - \sum_{e \in E_V} b_e M_r'(y_{e,+})(y_{e,+} - y_e) \le F(S_+) - F(S),$$
where $B$ denotes the sum of both alignment terms, both crowding penalties, and $C_\times$. Every living step accepts only if all amplitudes remain strictly positive, finite, and $D_{\text{lower}} \ge -10^{-11}$ (bisecting the physical interval up to depth 4 while preserving horizon `T` if needed). Record `F_U`, `F_V`, `C_×`, `F`, the discrete midpoint interaction split $\Delta C_\times = \frac{\beta}{2}\langle \Delta A, \bar B\rangle + \frac{\beta}{2}\langle \bar A, \Delta B\rangle$ (`A = H G_U H`, `B = H G_V H`), and externally prescribed control work separately.

---

## 2. Query Insertion, Readouts & Mandatory Causal Controls

### 2.1 Immutable Bath Query Insertion & Parity
For every evolutionary arm, construct the immutable insertion bath `(Z_anchors = U_T, C_cov = U_Tᵀ U_T, gamma_self = N λ_U, I_phi = I_phi(0))` and apply `insert_online_coherence_capital` with zero anchor drift, zero inter-query drift, and zero extra query CLR:
- Reference coordinates `Z_tr = insert(cross[:N], bath_T)` (self-excluded directed chemical edges).
- Held-out query coordinates `Z_te = insert(cross[N:], bath_T)` (strictly chemical `e7c` edges — zero held-out language vectors or class labels!).
- Class readout (`R768` available, `R128` fixed_labels): exact `sweep.predict` stable 10-NN on `Z_te @ Z_trᵀ`.
- Language readout (`qwen`, `zeronn`): exact reference-only 256D PCA (`project`/`frame`), orthogonal Procrustes `rotate(a_src, c_full)`, native-radius full-space scoring (`align.score`).
- Verify exact historical parity of `live_2d` against archived M2D-01/M3D-02/M3D-17, exact zero-time parity of `U_0` insertion against `fixed_2d`, and exact `β = 0` decoupling from `V, L`.

### 2.2 Complete Causal Control Suite (Run per Environment `E ∈ {q, p}`)
Shared across environments: `live_2d` (historical 8-step query CLR), `fixed_2d` (zero-time frozen insertion), `autonomous` (`β = 0`, `K` live), `autonomous_frozen_k` (`β = 0`, `K ≡ K⁰` continuation over `T = 4`).

Per-environment evolutionary controls (`{E}_*`):
1. `{E}_recip_live` **(Primary)**: Full 4-variable `(U, V, x, y)` reciprocal living lattice.
2. `{E}_oneway_clamped`: `V ≡ V_0, L ≡ L_0` fixed; `U, K` evolve under fixed external field.
3. `{E}_oneway_evolving`: `V, L` evolve autonomously (`β_V = 0`, zero `U→V` feedback) while driving `U, K` (`β_U = β`).
4. `{E}_recip_frozen_k`: `K ≡ K⁰` fixed; `U ↔ V` and `L` live. Alongside this trajectory, integrate a non-fed-back shadow amplitude $\dot{\tilde x}_e = R(\tilde x_e) G_{U_{\text{frozen}}, e} - 2 \tilde x_e / r$ (`x̃(0) = 2`).
5. `{E}_recip_frozen_l`: `L ≡ L⁰` fixed; `U ↔ V` and `K` live.
6. `{E}_recip_frozen_both`: `K ≡ K⁰` and `L ≡ L⁰` fixed; `U ↔ V` reciprocal oscillators only.
7. `{E}_recip_gain_k`: Replay live Frobenius scale $K_{\text{gain}}(t) = (\|K_{\text{live}}(t)\|_F / \|K^0\|_F) K^0$ at every full and midpoint stage while evolving fresh `(U, V, L)`.
8. `{E}_recip_rank0_k`: Replay live supported effective bond multiset at every full and midpoint stage in the initial `K^0` rank order (deterministic split-seeded undirected edge tie marks) while evolving fresh `(U, V, L)`.
9. `{E}_recip_frozrank_k`: Replay live supported effective bond multiset at every full and midpoint stage in the `recip_frozen_k` shadow rank order $a_e \tilde x_e(t)$ (deterministic split-seeded undirected edge tie marks, exact multiset preservation) while evolving fresh `(U, V, L)`. Also record `{E}_recip_frozrank_tieavg_k` (tie-averaging sensitivity) and log its squared-norm discrepancy.
10. `{E}_recip_sham`: Single preregistered cyclic derangement `P` (`default_rng([seed, 404])`) transforming `V_0 ↦ P V_0`, `L^0 ↦ P L^0 Pᵀ` for adaptation while keeping true reference correspondence for final target readouts.

### 2.3 Matched Static Estimator Family (S1–S5, Zero Living Dynamics)
Let `X = unit(cross[:N])`, `X_q = unit(cross[N:])` (row-L2-normalized directed chemical profiles), `W = cross[:N] / cross[:N].sum(1, keepdims=True)`, `W_q = cross[N:] / cross[N:].sum(1, keepdims=True)` (row-sum-normalized chemical affinities), and `E = H V_0` (centered environment matrix on `tr`). Use the fixed scale-normalized ridge grid `γ_m ∈ {0.01, 0.1, 1.0, 10.0}` (scaled by `tr(G)/N`, no held-out selection):
- **S1 (`static_nw`):** Direct neighborhood smoothing $\widehat Y_q = W_q Y_{\text{tr}}$ (one-hot argmax for classes; centered `256D` target chart for language).
- **S2 (`static_profile`):** Chemical profile `X, X_q` 256D PCA + Procrustes / 10-NN.
- **S3 (`static_ridge_g{001,01,1,10}`):** Reference-centered linear ridge on `X, X_q` onto one-hot classes and `256D` target chart.
- **S4 (`static_kridge_b_g*`, `static_kridge_full_g*`):** PSD kernel ridge on (a) $B = K^0 (K^0)^\top$, $B_q = k_q (K^0)^\top$ and (b) full unsparsified `e7c` similarity matrix with restored unit self-diagonal `sim[i, i] = 1.0`.
- **S5 (`{E}_static_env_smooth`, `{E}_static_env_ridge_g*`):** Static environment-informed smoothing $\Phi = [X,\; \text{unit}(W E)] / \sqrt{2}$, $\Phi_q = [X_q,\; \text{unit}(W_q E)] / \sqrt{2}$ evaluated by both 256D PCA + Procrustes / 10-NN and reference-centered ridge across the same 4-point `γ` grid.
- Also record unrestricted native-1024D target ridge (`*_native`) as secondary diagnostic comparators.

### 2.4 Secondary 3D Spatial vs 2D Graph Readout Sensitivity
Reuse the archived, hash-verified M3D-17 `safe_3d` and `safe_graph` blocks (`schur3d01/features.json.gz`, identical train-only 9-covariate residualization) via parameter-free Schur-product KPCA on `live_2d`, `autonomous`, `q_recip_live`, and `p_recip_live`, testing the spatial-reciprocity interaction `(recip_3d − auto_3d) − (recip_graph − auto_graph)`.

---

## 3. Four Preregistered Cross-Modal Decisions (`m = 4` Holm–Bonferroni, `α = 0.05`)

All four primary decisions test **cross-modal transfer** (zero direct access to the evaluated target modality during reciprocal adaptation), using the locked M3D-17 paired inference (`1,011` molecules averaged over 3 draws → `469` intact groups, `4,000` group-bootstrap resamples `seed=20261215`, `10,000` paired group sign flips `seed=20261217`, inverse-class weights for `R768`, uniform `1/1011` for Top-10):

| Decision | Primary Arm | Adaptation Environment | Held-Out Endpoint | Mandatory Comparator Set (ALL required) |
|---|---|---|---|---|
| **A1** | `q_recip_live` | Reference Qwen L14 ONLY | 768-label ATC-2 Macro Recall (`available`) | `live_2d`, `fixed_2d`, `autonomous`, `q_oneway_clamped`, `q_oneway_evolving`, `q_recip_frozen_k`, `q_recip_frozen_l`, `q_recip_frozen_both`, `q_recip_gain_k`, `q_recip_rank0_k`, `q_recip_frozrank_k`, `q_recip_sham`, plus all 19 S1–S5 static comparators for `q` |
| **A2** | `q_recip_live` | Reference Qwen L14 ONLY | ZeroNN Top-10 (`zeronn`) | Same 31 mandatory comparators |
| **B1** | `p_recip_live` | Reference 27D ATC-2 ONLY | Qwen2.5-1.5B L14 Top-10 (`qwen`) | `live_2d`, `fixed_2d`, `autonomous`, `p_oneway_clamped`, `p_oneway_evolving`, `p_recip_frozen_k`, `p_recip_frozen_l`, `p_recip_frozen_both`, `p_recip_gain_k`, `p_recip_rank0_k`, `p_recip_frozrank_k`, `p_recip_sham`, plus all 19 S1–S5 static comparators for `p` |
| **B2** | `p_recip_live` | Reference 27D ATC-2 ONLY | ZeroNN Top-10 (`zeronn`) | Same 31 mandatory comparators |

For each decision `D`, composite $p_{\text{raw}}(D) = \max_c p_{D,c}$, adjusted via Holm–Bonferroni across `m = 4` decisions (`p_holm4`). **PASS** requires `min_c Δ_c > 0`, `min_c CI_lo_c > 0`, and `p_holm4 < 0.05`. Note: because cached Qwen prompts mention drug class, `A1` and `B1` test cross-modal transfer without direct target access during adaptation rather than independent semantic ontology.

**Secondary endpoints & interactions (cannot rescue failed primary gates):** Within-modality `q_recip_live → qwen` & `strict_qwen`, `p_recip_live → available`, plasticity×reciprocity interaction `(recip_live − recip_frozen_k) − (autonomous − autonomous_frozen_k)`, 3D-vs-graph Schur interaction, native-1024D ridge comparators, `R128`, Top-1, swaps, cosine, shuffled-reference, and spelling-residual controls.

### Explicit Kill Conditions
- **Invalidity:** Any held-out leakage into reference adaptation/scaling/environment, parity failure, nonfinite state, nonpositive living amplitude, unresolved capital certification, rank `< 256`, or insertion drift invalidates the run.
- **Physical mechanism failure diagnostics (checked on reference dynamics):** Relative molecular bond motion `< 1e-3`, post-gain residual `< 1e-3`, live-vs-frozen reference-insertion Gram difference `< 1e-4`, final molecular PR `< 25%` of initial PR, `> 10%` of supported molecular bonds falling below half initial strength, or pilot 32-vs-64 max coordinate error `> 1e-3` / amplitude error `> 2e-3`.
- **Scientific falsification:** Failure against `autonomous`, either `oneway_*`, `recip_frozen_k`, `recip_gain_k`, `recip_frozrank_k`, `recip_sham`, or any matched S1–S5 static estimator falsifies the corresponding mechanistic claim. If all four primary decisions return HONEST NULL, close this reciprocal mechanism on the 1,011-drug cohort without outcome-driven retuning.

---

## 4. Lean 4 Formal Companion (`lean/ReciprocalLattice.lean`)

Verify under `lean -DwarningAsError=true` (`0 sorry`, axioms strictly `[propext, Classical.choice, Quot.sound]`):
1. **`centered_cross_geometry`:** Exact `O(D_u) × O(D_v)` gauge invariance of $C_\times(U, V)$, equivalence of centered Gram and cross-covariance forms, vanishing when either sheet is constant, and the crowding domination bound $C_\times \le \frac{\rho}{4}(\lambda_U \|G_U\|_F^2 + \lambda_V \|G_V\|_F^2)$ whenever $0 \le \beta \le \rho \sqrt{\lambda_U \lambda_V}$.
2. **`weighted_reciprocal_free_capital_ascent`:** Exact continuous-time derivative identity $\dot F \ge 0$ for the full envelope-weighted two-sheet `(U, V, x, y)` system using Foundation's `clrDrift`, with explicit separation into chemical capital, environmental capital, and reciprocal cross-work terms.
3. **`certified_reciprocal_step_ascent`:** Using `SettledLattice.clrCostSlope_strictMonoOn` and convexity of `clrCost`, prove $F(S') - F(S) \ge D_{\text{lower}}(S, S')$ and monotone capital sequences under the discrete step-acceptance rule.
4. **`reciprocal_midpoint_equivariance_and_decoupling`:** By induction over simultaneous projected midpoint steps, prove joint permutation equivariance under simultaneous relabeling of `(U, V, a, b)`, exact `β = 0` molecular independence from `(V, b, y)`, and transported-mark tie-breaking equivariance of rank assignment on supplied graphs.
