# R-X9 Pre-Registered Protocol — Arithmetic Curvature: The Clash of Addition and Multiplication on a Living Gauge Lattice

- **Epistemic tier:** `PRELIMINARY / EXPLORATORY` (empirical suite) paired with `PROVEN (Lean 4)` formal proofs in `experiments/geometry_of_number/arith_clash_proof/ArithClash.lean` (39 kernel-checked declarations, `0 sorry`, axioms $\subseteq \{\text{propext}, \text{Classical.choice}, \text{Quot.sound}\}$).
- **Standing rule:** Zero neural networks, zero backpropagation, zero supplied coordinates, labels, permutations, or multiplier values. Every living arm is a genuine continuous-time living coupled-oscillator lattice ($\dot Q \neq 0$, $\dot R \neq 0$, $\dot K \neq 0$) climbing a single unified 3-sector Free Coherence Capital $F(Q, R, K)$ using Foundation's unshifted `CLR` law.

---

## 1. Core Hypothesis

Addition (`+1`) and multiplication (`×g`) on a finite modular ring $(\mathbb{Z}_N, +1, \times g)$ **do not commute**; they obey the affine commutation clash $M_g \circ S = S^g \circ M_g$.

1. **Non-Abelian Arithmetic Curvature (Lean-proved obstruction + constructive witness):**
   - Under exact order-divisibility ($R_+^p = I$), affine conjugation ($R_\times R_+ = R_+^g R_\times$), and commutation ($R_\times R_+ = R_+ R_\times$) premises, any commuting gauge group — including flat couplings ($R = I$) and Abelian $SO(2)$ rotations — collapses to $R_+ = I$ modulo prime $p$ for $g \not\equiv 1 \pmod p$ (`abelian_prime_field_collapse`, `so2_gauge_collapse`). (A trivial collapsed representation can still saturate edge alignment, while losing site distinguishability.)
   - Lifting to connected non-Abelian $SO(6)$ supplies an explicit orthogonal witness satisfying $R_+^N = I$, $R_\times R_+ R_\times^\top = R_+^g$, and exact $+1$ site transport on $S^5$ for $g^3 \equiv 1 \pmod N$ (`so6_galois_exact_witness`, `q6_add_exact`, `q6_mul_exact`), with strictly non-zero commutator whenever $\cos\theta_0 \neq \cos\theta_1$ (`so6_nonabelian_curvature`). When $R_+$ has exact order $p$, the multiplier $g$ is uniquely readable from the blind gauge commutator $R_\times R_+ R_\times^\top = R_+^g$ (`multiplier_unique_from_gauge_conjugation`).
2. **Living Foundation `CLR` Lie-Pruning (Dynamic Redescending Advantage):**
   - Under planted false edges equal to `round(0.25 * n_obs_true)` per operator (`3/14 = 21.43%` false edges on $\mathbb{F}_{13}$, `4/20 = 20.0%` false edges on $\mathbb{F}_{19}$; `frac_lie = 0.25` relative to observed true edges) on incomplete scrambled prime fields ($\mathbb{F}_{13}, g=3$ and $\mathbb{F}_{19}, g=7$), Foundation's unshifted `CLR` bond dynamics $\dot K_e = \eta_K [R_0(K_e) c_e - 2 K_e / r]$ has an exact bifurcation at $c_{\text{crit}} = 4/r$ (`lie_pruning_below_death_line`, `truth_resting_above_death_line`).
   - Because bonds begin positive ($K_0 = 1$) and evolve with continuous inertia, `live` avoids the early collapse of memoryless redescending flows (`tukey_flow`) while eventually driving inconsistent lies toward $K_e \to 0$, achieving strictly lower gauge-commutator bias and sharper lie suppression than convex memoryless flows (`huber_flow`) on the exact same $S^5 \times SO(6)^2$ manifold.
3. **Prime vs. Composite Dimensionality Spectroscopy & Emergent CRT Factorization:**
   - Algebraically, the block direct sum of two $\det = -1$ orthogonal factor representations has $\det = (-1)(-1) = +1$ (`block_diag_ortho_and_det`, `crt_neg_det_lifts_to_SO`); Split B tests empirically whether the living lattice discovers this CRT direct sum $\mathbb{Z}_3 \oplus \mathbb{Z}_5$ in $SO(6)$ for composite $\mathbb{Z}_{15}$ ($g=2$) — plus its $\mathbb{Z}_3$ quotient at $SO(3)$ — while prime $\mathbb{F}_{17}$ ($g=2$, $\mathrm{ord}_{17}(2)=8$) remains frustrated through $SO(6)$ and transitions at $SO(9)$.
4. **Emergent Multi-Prime Ordering ($2 < 3 < 5$) & Topological Determinant Lifting:**
   - Algebraically, lifting any $\det = -1$ orthogonal block via $A \oplus (-1)$ yields $\det = +1$ (`crt_neg_det_lifts_to_SO`); Split C tests empirically whether connected $SO(6)$ accommodates $\times 2$ while obstructing odd 6-cycles $\times 3, \times 5$ on scrambled $\mathbb{F}_7$ with anonymous $\{2, 3, 5\}$, and whether lifting to $SO(7)$ unlocks all three and recovers the exact prime identities and ordering $2 < 3 < 5$ purely from gauge commutators.

---

## 2. Living Lattice Dynamics & Exact Mapping to `ArithClash.lean`

State space: $(Q, R, K) \in (S^{D-1})^N \times SO(D)^{M_{\text{op}}} \times \mathbb{R}_+^{|E|}$.

Unified 3-sector Free Coherence Capital:
$$F(Q, R, K) = \sum_{e=(u,v,a)} K_e \langle q_v, R_a q_u \rangle - \sum_e U_r(K_e) - \frac{\gamma_1}{2}\left\|\sum_{i=0}^{N-1} q_i\right\|_2^2 - \frac{\gamma_2}{4N}\sum_{i,j=0}^{N-1} \langle q_i, q_j \rangle^2,$$
where:
- $U_r(k) = \int_0^k \frac{2s}{r R_0(s)}\,ds$ with $R_0(s) = I_1(s)/I_0(s)$ (`maintenance_u`, 16-point Gauss–Legendre quadrature on the physical bond range $[0, 6]$ achieving $< 4 \times 10^{-15}$ error vs `scipy.integrate.quad`, with automatic 32-point fallback for $k > 6$). This equals Foundation's `clrCost` up to the additive constant $-U_r(0)$ and has identical derivative $U_r'(k) = 2k / (r R_0(k))$.
- The Lean theorem `unified_space_gauge_clr_ascent` uses $\gamma_{2,\text{Lean}} = \gamma_2 / N > 0$.

Continuous-time Riemannian + `CLR` ascent flow:
- **Spins:** $\dot q_i = \Pi_{T_{q_i} S^{D-1}}(\nabla_{q_i} F)$, integrated via midpoint RK2 with unit-sphere renormalization.
- **Gauges:** $M_a = \sum_{e=(u,v,a)} W_e q_v q_u^\top$, $\Omega_a = \tfrac{1}{2}(M_a R_a^\top - R_a M_a^\top) \in \mathfrak{so}(D)$, $\dot R_a = \eta_R \Omega_a R_a$, integrated via the exact orthogonal Cayley retraction $C(\alpha \Omega_a) = (I - \alpha \Omega_a)^{-1}(I + \alpha \Omega_a) \in SO(D)$ (`cayley_is_orthogonal`).
- **Bonds:** $\dot K_e = \eta_K [R_0(K_e) c_e - 2 K_e / r]$ with $c_e = \langle q_v, R_a q_u \rangle$ and floor $K_{\min} = 10^{-9}$.
- **Memoryless continuous-time M-estimator rivals (`huber_flow`, `tukey_flow`):** Exact continuous-time RK2 Riemannian gradient ascent on $F_M(Q, R) = -\sum_e \rho_M(\|q_v - R_a q_u\|_2; \delta) - \tfrac{\gamma_1}{2}\|\sum q_i\|^2 - \tfrac{\gamma_2}{4N}\|Q^\top Q\|_F^2$ with identical integrator, horizon, regularizers, and symmetric multi-start unsupervised selection.

### Locked `live` Physics Parameters (Pre-Registered; Zero Eval Tuning)

| Split | Dimensions $D$ | `steps` | `dt` | `gamma1` | `gamma2` | `eta_R` | `eta_K` | `r_clr` | `K_init` | `n_restarts` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Split A (`eval_a_f13`, `eval_a_f19`) | `6` | `3000` | `0.04` | `0.2` | `1.5` | `1.2` | `0.25` | `4.6` | `1.0` | `5` |
| Split B (`eval_b_z15`, `eval_b_f17`) | `2, 3, 6, 9` | `2500` | `0.04` | `0.2` | `2.5` | `1.2` | `0.25` | `6.0` | `1.0` | `3` |
| Split C (`eval_c_f7`) | `2, 6, 7` | `2500` | `0.04` | `0.2` | `3.0` | `1.2` | `0.25` | `4.8` | `1.0` | `3` |

- Every multi-start arm on Split A (living, ablated, memoryless M-flow, alternating Procrustes) receives the **exact same `n_restarts = 5` unsupervised budget** (and `3` on Splits B & C), selecting per world strictly by its own internal objective ($F$, $F_{\text{Huber}}$, $F_{\text{Tukey}}$, or observed alignment). Zero ground-truth labels ever enter restart selection.
- Every trajectory `(world_id, restart_idx)` is initialized strictly from `(init_seed_tag, world_id, restart_idx)` so any noncontiguous subset reproduces its full-batch trajectory bit-for-bit.

---

## 3. Strictly Disjoint Splits & Dev Hyperparameter Selection

| Split | Worlds | Ring / Multipliers | `frac_obs` | `frac_lie` | Seed Range | Role |
|---|---:|---|---:|---:|---|---|
| `dev_f13` | 10 | $\mathbb{F}_{13}$, $g=3$ | 0.85 | 0.25 | `910000..910009` | Rival/control tuning only |
| `dev_f19` | 10 | $\mathbb{F}_{19}$, $g=7$ | 0.85 | 0.25 | `910100..910109` | Rival/control tuning only |
| `eval_a_f13` | 30 | $\mathbb{F}_{13}$, $g=3$ | 0.85 | 0.25 | `920000..920029` | Confirmatory Gates 1–4 |
| `eval_a_f19` | 30 | $\mathbb{F}_{19}$, $g=7$ | 0.85 | 0.25 | `921000..921029` | Confirmatory Gates 1–4 |
| `eval_b_z15` | 16 | $\mathbb{Z}_{15}$, $g=2$ | 0.87 | 0.00 | `930000..930015` | Confirmatory Gate 5 |
| `eval_b_f17` | 16 | $\mathbb{F}_{17}$, $g=2$ | 0.87 | 0.00 | `931000..931015` | Confirmatory Gate 5 |
| `eval_c_f7` | 32 | $\mathbb{F}_{7}$, scrambled $\{2,3,5\}$ | 0.86 | 0.00 | `940000..940031` | Confirmatory Gate 6 |

- `world.assert_disjoint()` enforces zero seed overlap across all 7 splits, zero secret-permutation collisions between `dev` and `eval_a`, and strict mutual disjointness of observed true edges, planted lies, and held-out true edges.
- **Dev selection (`baselines.select_dev_hyperparameters`):** Tunes ONLY `ungated_clr` (`ungated_c_drive ∈ {0.75, 0.85, 0.90, 0.95}`), `huber_flow` (`m_delta ∈ {0.25, 0.35, 0.50, 0.70}`), `tukey_flow` (`m_delta ∈ {0.80, 1.00, 1.30, 1.60}`), `huber_irls_procrustes` (`delta ∈ {0.30, 0.50, 0.80}`), and `tukey_irls_procrustes` (`delta ∈ {0.80, 1.10, 1.50}`) strictly on `dev_f13 + dev_f19` at the exact evaluation horizon and 5-restart budget.

---

## 4. Arms, Observables & Mid-Flight Causal Interventions

### Split A Arms (18 total on each of 60 worlds)
- **Primary:** `live`
- **Classical non-oscillator baselines (5):** `transition_table`, `spectral_procrustes`, `fixed_alt_procrustes`, `huber_irls_procrustes`, `tukey_irls_procrustes`
- **Ablated lattice controls (6):** `frozen_k` ($\dot K=0$), `ungated_clr` (constant mean-field drive), `flat_living` ($R_a = I_6$, living $Q, K$), `abelian_so2` ($SO(2)$, living $Q, R, K$), `frozen_r` ($\dot R=0$, living $Q, K$), `frozen_q` ($\dot Q=0$, living $R, K$)
- **Memoryless continuous-time gauge-flow rivals (2):** `huber_flow`, `tukey_flow`
- **Mid-flight causal bond interventions at `step = 1500` (4):**
  - `live_fork`, `preserved_k_held`, and `scrambled_k_held` all select their per-world restart strictly from **pre-intervention Free Coherence Capital** $F(1500)$, guaranteeing a bit-exact shared pre-intervention history $(Q(1500), R(1500), K(1500))$ across all three arms on 60/60 worlds:
    - `live_fork`: unperturbed live continuation from the shared pre-intervention state.
    - `preserved_k_held`: holds the learned `CLR` bond vector $K(1500)$ fixed through step `3000` while $(Q, R)$ continue evolving.
    - `scrambled_k_held`: applies a deterministic non-identity permutation of $K(1500)$ within each operator (preserving the exact per-operator sorted multiset, mean, variance, and sparsity of bond weights) and holds fixed through step `3000`.
  - `restored_k`: copies $K(1500)$, scrambles a copy, immediately restores the exact snapshot, and continues `live` through step `3000` using standard final-objective selection (must match `live` bit-for-bit across `Q, R, K, best_restart, F_end_all`).

### Observables (All Out-of-Sample / Unsupervised)
- `held_add`: top-1 nearest-neighbor accuracy on held-out `+1` edges.
- `held_mul`: top-1 nearest-neighbor accuracy on held-out `×g` edges.
- `zshot`: mean top-1 accuracy on unseen non-commuting compositions $g(x+1)$ via $R_\times R_+$ and $gx+1$ via $R_+ R_\times$ across all $x \in \mathbb{Z}_N$.
- `arith_acc = (held_add + held_mul + zshot) / 3`: primary composite arithmetic accuracy.
- `g_exact`: indicator that blind gauge-commutator decoding $\arg\min_{k \in \{1,\dots,N-1\}} \|R_m R_+ R_m^\top - R_+^k\|_F$ recovers every secret multiplier exactly.
- `comm_err`: Frobenius gauge-closure defect $\|R_m R_+ R_m^\top - R_+^{g_m}\|_F$ (lower is better).
- `obs_align`, `held_align`: mean cosine alignment $\langle q_v, R_a q_u \rangle$ on observed and held-out edges.
- `auc_W`, `lie_weight_ratio`: rank AUROC of final bond/estimator weights $W_e$ separating true edges from planted lies, and ratio $\overline{W}_{\text{lie}} / \overline{W}_{\text{true}}$ (lower means stronger lie pruning).
- `crt_mod3`, `crt_mod5` (Split B $\mathbb{Z}_{15}$): mean cosine similarity of same-residue pairs minus different-residue pairs modulo 3 and modulo 5.

---

## 5. Statistical Inference & Pre-Registered Gates

- **Primary inference:**
  - **Continuous paired / one-sample comparisons:** Deterministic 100,000-draw stratified studentized null-centered paired bootstrap testing the composite mean null $H_0: \sum_g w_g \mathbb{E}[d_g] = 0$ with fixed registered weights $w_g = n_g / n$ (stratified by field $\mathbb{F}_{13}/\mathbb{F}_{19}$ on Split A). Under standard finite-moment and smooth/non-lattice regularity conditions, the studentized statistic is asymptotically pivotal with $O(n^{-1})$ second-order accuracy; finite-sample accuracy can degrade under heavy skewness or lattice discreteness, so secondary descriptive two-sided Wilcoxon signed-rank $p$-values are also reported. If a comparison has zero within-stratum variance (`se_obs <= 1e-15`), `studentized_available` is set to `false` and exact finite-sample two-sided sign inference is used rather than awarding `1/(n_boot+1)`. Equal-tailed studentized bootstrap-$t$ and percentile 95% CIs are reported descriptively (no gate consumes a CI).
  - **Bounded discrete paired accuracy endpoints (Gate 6 `so6_det_obstruction_even_vs_odd`, `so7_vs_so6_arith_acc`, `so7_vs_so6_held_mul`, `so7_vs_so2_arith_acc`):** Exact finite-sample-valid fixed-$\lambda$ bounded-mean e-value test (`paired_bounded_mean_evalue`, pre-registered $\lambda = 0.95$) using $E = \tfrac{1}{2}[\prod_i (1 + \lambda d_i) + \prod_i (1 - \lambda d_i)]$ and $p_{\text{raw}} = \min(1, 1/E)$. For any independent $d_i \in [-1, 1]$ with $\mathbb{E}[d_i] = 0$, $\mathbb{E}[E] = 1$ identically, yielding exact finite-sample Type I error control by Markov's inequality without symmetry, normality, or asymptotic assumptions and without zero-variance degeneracy; descriptive percentile 95% bootstrap CIs and Wilcoxon signed-rank $p$-values are also recorded.
  - **Paired binary recovery endpoint (Gate 6 `so7_vs_so2_exact_prime_order`):** Exact finite-sample two-sided McNemar test (`scipy.stats.binomtest` on discordant pairs), avoiding discrete zero-variance discontinuities while sharing Gate 6's Holm family.
  - **Unpaired two-sample comparisons (Split B $\mathbb{Z}_{15}$ vs $\mathbb{F}_{17}$):** Deterministic 100,000-draw Welch-studentized null-centered two-sample bootstrap testing $H_0: \mathbb{E}[X] = \mathbb{E}[Y]$ without assuming equal variances, paired with descriptive two-sided Mann–Whitney $U$ $p$-values (and exact two-sided permutation fallback $\min(1, 2 / \binom{n_x+n_y}{n_x})$ with `studentized_available = false` if `se_obs <= 1e-15`).
  - **Multiple testing:** Exact step-down Holm–Bonferroni (`p_holm < 0.01`) applied gate-wise across all primary tests in each gate.

### Six Pre-Registered Gates (ALL 6 MUST PASS for `VERDICT = PASS`)

1. **Gate 1 — Living Physics, Capital Balance, $SO(D)$ Orthogonality, Restoration, Causal Fork Identity & Step-Halving Refinement:**
   - Capital monotonicity (`live_min_dF_all >= -1e-7`) and discrete telescoping consistency (`live_balance_err < 1e-10`) monitored across Split A `live` (`eval_a_f13`, `eval_a_f19`) AND every dimension of Split B (`z15`, `f17` at $SO(2), SO(3), SO(6), SO(9)$) and Split C (`f7` at $SO(2), SO(6), SO(7)$).
   - `max_ortho_err < 1e-12`, `max_det_err < 1e-12`, `max_norm_err < 1e-12` across all continuous gauge arms.
   - `restored_k` matches `live` bit-for-bit (`max_abs_diff == 0.0` across `Q, R, K, best_restart, F_end_all`).
   - Matched causal fork: `live_fork`, `preserved_k_held`, and `scrambled_k_held` share exact `best_restart` and pre-intervention `(Q, R, K, F)` (`max_abs_diff == 0.0`), and `preserved_k_held` & `scrambled_k_held` share exact per-operator sorted `K` (`max_abs_diff == 0.0`).
   - Noncontiguous refinement subset (`world_ids = [0, 7, 14, 21]` per field, 8 worlds total): `coarse_vs_eval_max_diff == 0.0`, fine (`dt=0.02, steps=6000`) `min_dF_all >= -1e-7`, and mean refinement convergence `|Δarith_acc| <= 0.02`, `|Δheld_align| <= 0.01`, `|Δcomm_err| <= 0.05`.
2. **Gate 2 — Corrupted Prime Fields (`eval_a`, 60 worlds):**
   - `live` beats ALL 5 classical baselines and ALL 6 ablated lattice controls on `arith_acc` (`mean_diff > 0`, `p_holm < 0.01`).
   - `live` achieves `g_exact >= 0.70`, while Abelian `abelian_so2` collapses (`g_exact <= 0.15`).
3. **Gate 3 — Dynamic `CLR` Lie-Pruning vs. Memoryless Continuous-Time M-Estimator Flows (`eval_a`, 60 worlds):**
   - `live` beats `tukey_flow` on `arith_acc` (`mean_diff > 0`, `p_holm < 0.01`).
   - `live` beats `huber_flow` on commutator fidelity (`comm_err` lower) and lie-weight suppression (`lie_weight_ratio` lower), all `p_holm < 0.01` (directly testing dynamic redescending pruning below `4/r` against convex Huber's irreducible outlier floor).
   - `arith_acc`, `held_align`, and `auc_W` vs `huber_flow` are reported transparently in `secondary_diagnostics`.
4. **Gate 4 — Matched Pre-Intervention Causal Readout of Learned `CLR` Bond Memory (`eval_a`, 60 worlds):**
   - `preserved_k_held` beats distribution-matched `scrambled_k_held` on `arith_acc` and `comm_err` (`p_holm < 0.01`), and matched `live_fork` beats `scrambled_k_held` on `arith_acc` (`p_holm < 0.01`).
   - `live` achieves `mean(auc_W) >= 0.85` and `mean(lie_weight_ratio) <= 0.30`.
5. **Gate 5 — Prime vs. Composite Dimensionality Spectroscopy & Emergent CRT (`eval_b`, 16 $\mathbb{Z}_{15}$ + 16 $\mathbb{F}_{17}$):**
   - At $SO(3)$: $\mathbb{Z}_{15}$ beats $\mathbb{F}_{17}$ on `obs_align` and has `crt_mod3 > 0` (`p_holm < 0.01`).
   - At $SO(6)$: composite $\mathbb{Z}_{15}$ beats prime $\mathbb{F}_{17}$ on `arith_acc`, `obs_align`, and `comm_err` (lower), achieves `arith_acc >= 0.80`, and exhibits BOTH `crt_mod3 > 0` and `crt_mod5 > 0` (`p_holm < 0.01`).
   - Prime $\mathbb{F}_{17}$ phase transition $SO(6) \to SO(9)$: sharp jump in `arith_acc` and `obs_align` and sharp drop in `comm_err` (`p_holm < 0.01`), reaching `arith_acc >= 0.90` at $SO(9)$.
6. **Gate 6 — Emergent Multi-Prime Ordering $2 < 3 < 5$ & Determinant Lifting (`eval_c`, 32 $\mathbb{F}_7$ worlds):**
   - In $SO(6)$: topological determinant obstruction separates even `×2` from odd `{×3, ×5}` (`mul_acc(×2) > mul_acc({×3, ×5})`, `p_holm < 0.01`).
   - Lifting $SO(6) \to SO(7)$ jumps `arith_acc` and `held_mul` and plunges `comm_err` (`p_holm < 0.01`), beats $SO(2)$ on both `arith_acc` and exact anonymous prime recovery `g_exact` (`p_holm < 0.01`), and recovers all three anonymous prime identities & ordering `2 < 3 < 5` at rate `>= 0.85`.

---

## 6. Execution Lock, Custody & Bit-Exact Replay

- `run.py` binds `--repo` strictly to the executing checkout `ROOT`, requires a clean Git `HEAD` matching `--pin`, hashes every tracked file in `arith_clash/` and `arith_clash_proof/` into `pre_run_bundle_sha256`, and archives `lock.json`, `dev_selection.json`, all raw `.npz` arrays, `report.json`, and `receipts.sha256` (with volatile wall time and peak RSS separated into `runtime.json`).
- Both `--check` and genuine full `--replay` authenticate `receipts.sha256` and bind executing `HEAD` + source bundle digests strictly to `lock.json` **before** entering `process()`. `--replay` checks literal bit-exactness across JSON files and every `.npz` array's shape, dtype, and canonical contiguous bytes.
