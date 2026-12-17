# M3D-16 · Living 3D Intra-Molecular Coupling Dynamics & Nonlinear Atlas Settling on the 1,011-Drug Bridge

**HYPOTHESIS · 17 December 2026 · local preregistration**

Prior studies on this 1,011-drug cohort tested strictly static 3D molecular fields (`R3D v1.1`–`v3`, `M3D-02`) and ran cross-molecule Coherence Learning Rule (`CLR`) updates deep in the weak-coupling linear tail (`k ≈ 0.032 ≪ K* ≈ 11.97`, departing by `< 0.22%` from linear `R₀(k) = k/2`). In `M3D-02`, stapling a static 49D Debye block onto a frozen 256D 2D map raised 768-label drug-class recall by `+1.38 pp` (matched by 2D bond paths at `+1.57 pp`) while slightly reducing Qwen Top-10 retrieval (`−0.89 pp`).

Here we test two decoupled living-lattice (`dK/dt ≠ 0`) mechanisms on the exact locked 1,011-drug cohort and 15 scaffold-disjoint splits, strictly locally on CPU with zero neural networks, zero learned parameters, and zero new model inference:

1. **Gate A (Scale 1 — Living Intra-Molecular 3D Coupling Lattice):** Evolve a deterministic, seed-free, $E(3)$-invariant, atom-permutation-equivariant coupled-oscillator lattice `(U(t), K(t))` **inside** each of the 1,011 explicit-H pH 7.4 3D drug molecules under the exact vector free-coherence-capital gradient flow, read out via graph-safe living interaction spectra using the verified Rung 2.5 LP096 atomic form factors, and combine with the locked 2D atlas via parameter-free Schur-product fusion.
2. **Gate B (Scale 2 — Nonlinear Supercritical Cross-Molecule CLR):** Lift query-to-anchor CLR couplings from the dormant linear tail into CLR's active nonlinear band (`median x₀ = 2.0`, `r = 25`, `T = 4.0`) and test whether nonlinear adaptive neighbor reorganization outperforms matched frozen, uniform-gain, saturated, linearized-CLR, and **rank-preserving matched-sharpening** controls.

**PRELIMINARY / EXPLORATORY** is the epistemic ceiling. The 1,011-drug development cohort, the 15 archived M2D-01 splits, and prior static M3D-02/R3D scores are already known. Calibration of integration horizon and crowding penalty used **only** physical diagnostics (free-capital monotonicity, participation ratio, bond growth/attenuation, and step refinement) on the outcome-blind 10-molecule M3D-01 pilot panel and fold-0/draw-0 edge statistics with zero access to drug-class labels or language targets. Lock this protocol before running any new predictive evaluation.

---

## 1. Scale 1 — Living Intra-Molecular Free-Capital Dynamics

### Physical Coupling Initialization (`K⁰`)
For each explicit-H pH 7.4 drug molecule (`n` atoms, archived atom order verified against `r3d_v1_1_best_conformers.json`, `Z ∈ {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}`, archived MMFF94s + enolate-symmetrized partial charges `q_i`, and verified covalent bonds):

- Let `b_ij ∈ {0, 1, 1.5, 2, 3}` be the covalent bond order (`0` for nonbonded pairs).
- Let `hops_ij` be topological graph hop distance. Define MMFF94s-consistent nonbonded scaling `s_ij = 0` for `hops ≤ 2`, `s_ij = 0.75` for `hops = 3` (1–4 pairs), and `s_ij = 1.0` for `hops ≥ 4`.
- Let `d_ij` be the pairwise distance matrix in Ångströms: Euclidean 3D distance `‖x_i − x_j‖₂` for spatial arms, or Pyykkö–Atsumi bond-length shortest-path distance (`v1.build_bond_length_graph_matrix`) for the exact matched 2D topological arm (`live_2d_topo`).
- Let `r_sum,ij = r_vdW(Z_i) + r_vdW(Z_j)` using Bondi van der Waals radii (`v1.BONDI_VDW_A`). Define the smooth contact envelope `w(d_ij) = exp(−½ (d_ij / r_sum,ij)²)` on `s_ij > 0`.
- Define the water-screened electrostatic pair energy (exact `r3d_v1_physics.py` constants at 298.15 K: `C_e = 332.063713 kcal·Å/(mol·e²)`, `ε_w = 78.4`, `κ = 1/7.85 Å⁻¹`, `k_B T = 0.5924849 kcal/mol`):
  $$E^{\text{scr}}_{ij} = \frac{C_e\, q_i q_j}{\varepsilon_w\, d_{ij}} e^{-\kappa d_{ij}}, \qquad \beta_{ij} = \exp\!\left(\operatorname{clip}\!\left(-\frac{E^{\text{scr}}_{ij}}{k_B T},\, -3,\, 3\right)\right).$$
- The symmetric zero-diagonal initial coupling matrix is:
  $$K^0_{ij} = b_{ij} + s_{ij}\, w(d_{ij})\, \beta_{ij} \qquad (i \ne j), \qquad K^0_{ii} = 0.$$
  This is an effective pure-physics affinity model (not an MMFF94s force-field simulation) with zero learned parameters.

### Exact Coupled Vector Free-Capital Law (`dK/dt ≠ 0`)
Each atom `i ∈ {1,…,n}` carries a unit oscillator vector `u_i(t) ∈ S^{n−1}` initialized deterministically at the identity matrix `U(0) = I_n` (zero random seeds; exact atom-permutation equivariance `U'(t) = P U(t) Pᵀ`, `K'(t) = P K(t) Pᵀ`, and exact `E(3)` invariance). Let `G(t) = U(t) U(t)ᵀ` be the alignment matrix (`G_ij = u_i · u_j`). The joint free coherence capital (extending `Foundation.Rung0.JointCoherenceAscent` to unit vectors with fixed nematic crowding penalty `λ`) is:
$$\mathcal{F}_\lambda(U, K) = \sum_{i<j} K_{ij} G_{ij} - \sum_{i<j} V_r(K_{ij}) - \frac{\lambda}{4} \|U^\top U\|_F^2, \qquad V_r'(K) = \frac{2K}{r\, R_0(K)}, \quad R_0(K) = \frac{I_1(K)}{I_0(K)}.$$
The coupled trajectory evolves simultaneously under:
$$\dot{u}_i = \mu\, \Pi_{u_i}\!\left(\sum_j K_{ij} u_j - \lambda \sum_j G_{ij} u_j\right), \qquad \dot{K}_{ij} = \eta \left[G_{ij}\, R_0(K_{ij}) - \frac{2 K_{ij}}{r_{\text{mol}}}\right] \quad \text{on } K^0_{ij} > 0,$$
where `Π_{u_i}(v) = v − (v·u_i) u_i` is tangent projection onto `S^{n−1}`, with locked physical parameters:
- Fixed coordination `r_mol = 8.0` (independent of atom count `n` to prevent artificial size confounding),
- Fixed nematic crowding penalty `λ = 0.25` (prevents trivial consensus collapse while preserving exact free-capital ascent),
- Bond rate `η = 1.0`,
- Per-molecule mobility `μ = 1 / max_i ∑_j K⁰_{ij}`,
- Horizon `T = 8.0`, integrated via `48` explicit midpoint steps (`Δt = 1/6`) with row L2 renormalization of `U`.
  Analytically, since `−3/4 K ≤ dK/dt ≤ +1/4 K`, every supported bond remains strictly positive (`K_ij(t) > 0`) throughout without clamping; verify `K_ij(t) > 0`, finite values, and exact discrete free-capital ascent on the 10-molecule pilot alongside a `96`-step refinement check.

### Graph-Safe 49D Living Interaction Spectra
Define the nonnegative resonant pair weight `W_ij = ½ K_ij(T) (1 + G_ij(T))` for `i ≠ j` (`W_ii = 0`). Using the verified Rung 2.5 LP096 living atomic form factors `f_i(k)` on the locked 24-point grid `k ∈ [0.3, 6.0] Å⁻¹` and archived charges `q_i`:
$$L_f(k) = \frac{\sum_{i \ne j} W_{ij}\, f_i(k)\, f_j(k)\, \operatorname{sinc}(k d_{ij})}{\sum_i f_i(0)^2}, \qquad L_q(k) = \frac{\sum_{i \ne j} W_{ij}\, q_i q_j\, \operatorname{sinc}(k d_{ij})}{\sum_i q_i^2},$$
where `sinc(x) = sin(x)/x`. Concatenate `[L_f(k) (24D), L_q(k) (24D), E_int (1D)]` into a matched **49D** feature vector, where `E_int = ∑_{i<j} s_ij E^{scr}_{ij}` is the exact `r3d_v1_physics.py` screened electrostatic energy scalar (`d_ij` matched to the arm's geometry). Because `L_f` and `L_q` are signed interaction spectra (not log-powers), **zero clipping** occurs on either Euclidean or shortest-path metrics, including Buprenorphine.

### Matched Molecular Arms (Extracted Once, Outcome-Blind)
1. `live_3d`: Full living `(U(T), K(T))` on Euclidean 3D `d_ij`.
2. `frozen_3d`: Evolving `U(t)` on frozen `K(t) ≡ K⁰` (`dK/dt = 0`), Euclidean 3D.
3. `gain_3d`: Evolving `U(t)` on uniformly scaled `K_gain(t) = K⁰ · ‖K_live(t)‖_F / ‖K⁰‖_F` matched step-by-step to `live_3d`'s Frobenius norm, Euclidean 3D.
4. `static_k0_3d`: Static initial state `U = I_n` (`G_ij = 0` for `i ≠ j`, `W_ij = K⁰_{ij}/2`), Euclidean 3D.
5. `live_2d_topo`: Identical living `(U(T), K(T))`, covalent bonds, charges, and readout replacing **only** `d_ij` with 2D bond-length shortest-path distance (`v1.build_bond_length_graph_matrix`).
6. `live_3d_noq_init`: Living 3D with electrostatic Boltzmann factor disabled (`β_ij ≡ 1`) in `K⁰` while keeping true `q_i` in the 49D readout (isolates electrostatic guidance of living evolution).
7. `live_3d_qshuf`: Living 3D with charges `q` deterministically permuted within each molecule (`default_rng([20261217, mol_id])`) in both `K⁰` and readout (charge-placement null).
8. `uniform_3d`: Archived M3D-02 uniform spatial Debye (`D1_log + D2`, 49D) for direct continuity with M3D-02.
9. `sham` (per-split): Reference-only cyclic permutation of residualized `live_3d` blocks (`default_rng([split_seed, 302])`), query unchanged.

---

## 2. Gate A — Parameter-Free Schur-Product Fusion on the Locked 15 Splits

Reuse the exact locked 15 splits from `M2D-01` / `M3D-02` (`5` scaffold-disjoint folds × `3` draws, `N = 768` ordered references, `202–203` held-out queries per fold, exact `469` structure groups, `max OOF ECFP4 < 0.40`, `27` WHO ATC-2 classes, cached `Qwen2.5-1.5B` L14 and `ZeroNN` 1,024D targets). Require exact bitwise parity with archived M2D-01 / M3D-02 `live_2d` class votes and Top-10 Qwen/ZeroNN decisions.

Holding the `256D` Coherence Capital 2D trajectory (`N=768, D=256, p=0.5, steps=400`, exact `sweep.capital`) fixed across all Gate A molecular additions:
1. Residualize each 49D molecular block strictly on training references (`tr`) against the exact M3D-02 9-covariate nuisance matrix (`v1.TrainOnly2DSizeResidualizer`, ridge `0.01`, standardized raw + signed-log covariates), then row-L2-normalize to unit vectors `B_tr, B_te`.
2. Form the parameter-free Schur-product kernel (exact PSD closure by Lean 4 `posSemidef_hadamard_schur`, zero tuned fusion weights):
   $$K_{\text{tt}} = (Z_{\text{tr}} Z_{\text{tr}}^\top) \odot \frac{1 + B_{\text{tr}} B_{\text{tr}}^\top}{2}, \qquad K_{\text{qt}} = (Z_{\text{te}} Z_{\text{tr}}^\top) \odot \frac{1 + B_{\text{te}} B_{\text{tr}}^\top}{2}.$$
3. **Class readout (`128` and `768` labels):** Exact unweighted 10-NN stable vote (`sweep.predict`) directly on `K_qt[:, :m]`.
4. **Language readout (`Qwen L14`, `ZeroNN`):** Reference-centered Kernel PCA on `K_tt` (`d = 256` top positive modes, verify `rank ≥ 256`), project `K_qt` into the reference-centered eigenbasis, row-L2-normalize, fit orthogonal Procrustes on `768` references only, and score in full training-centered native target space (`geometry_transfer.candidate_axes` + `align.score`).
5. **Secondary Gate A comparisons:** Standalone 32D block-only maps (`only_live_3d`, `only_frozen_3d`, `only_live_2d_topo`, `only_uniform_3d`), M3D-02 `16:7` additive concatenation (`add_live_3d`, `add_live_2d_topo`), shuffled-reference correspondences, and privileged spelling-residual sensitivity.

---

## 3. Gate B — Nonlinear Supercritical Cross-Molecule CLR

To test whether lifting cross-molecule query CLR out of the dormant `k ≈ 0.032` linear tail creates genuine adaptive neighborhood reorganization:

### Primary Track B1 (Decoupled on the Exact Locked 2D Bath)
For each of the 15 splits, take the exact 25-NN reference-normalized edges `cross` and the settled `256D` Coherence Capital bath from `sweep.capital`:
1. Compute the reference-only scale `a = 2.0 / median(cross[:768][cross[:768] > 0])` so scaled positive edges start at median `x₀ = 2.0` (where `R₀(x)` departs `~30%` from linear `x/2`).
2. Keep the 25-neighbor query support `M = (cross[768:] > 0)` fixed. Evolve `x(t)` on `M` from `x₀ = a · cross[768:]` over horizon `T = 4.0` via `16` explicit midpoint steps (`r = 25, η = 1.0`), recomputing `c(t) = insert(x(t)/a, bath) @ Z_anchorsᵀ` at every stage:
   $$\dot{x}_{qj} = c_{qj}\, R_0(x_{qj}) - \frac{2 x_{qj}}{25}.$$
   Log a `32`-step refinement check on fold 0 draw 0. Insert final scaled edges `x_T / a` into `bath` to obtain `q_live`.
3. **Five mandatory matched controls (identical bath, identical 25-neighbor support, identical readout & Procrustes chart):**
   - `nl_frozen`: `x₀` (no edge evolution).
   - `nl_gain`: `x₀ · ‖x_T‖₂ / ‖x₀‖₂` per query row (matches exact final edge strength).
   - `nl_saturated`: `K* = 11.965703…` (positive equilibrium of `R₀(K) = 2K/25`) on `M`.
   - `nl_linear_clr`: Identical 16-step midpoint feedback loop replacing `R₀(x)` with `x/2` (isolates necessity of Bessel nonlinearity).
   - `nl_rank_matched`: For each query row, sort `x_T` on `M` descending and assign those exact values in the descending rank order of `x₀` (deterministic tie-break by anchor index). Preserves the exact weight multiset, `ℓ₁`/`ℓ₂` norms, entropy, and effective concentration while removing adaptive neighbor reordering.
   - *(Diagnostic)* `nl_no_feedback`: Evolve `x(t)` with alignment frozen at `c(0)` (isolates recurrent re-insertion feedback).

### Secondary Track B2 (Coupled 3D-Living Atlas — Fused Graph Entering the Bath & Query CLR)
To test whether living 3D molecular geometry interacts with nonlinear atlas CLR when 3D enters the graph **before** settling, construct the Schur-fused sparse 25-NN graph directly from `S_fuse = S_2D · (1 + B_iᵀ B_j)/2` (strictly train-only residualized `B`) for `live_3d` and matched `live_2d_topo`, settle a `256D` Coherence Capital bath (`400` steps) on each, and run the same nonlinear query CLR (`fused_live3d_nl_live` vs `fused_live3d_nl_frozen`, `fused_live3d_nl_gain`, `fused_live3d_nl_rank_matched`, plus `fused_topo_nl_live` vs `fused_topo_nl_frozen`) to evaluate the exploratory factorial interaction `Δ_int`.

---

## 4. Preregistered Confirmatory Decisions, Statistics & Kill Conditions

### Four Co-Primary Gate × Outcome Decisions (`m = 4` Holm–Bonferroni, `α = 0.05`)
Every decision uses paired molecule-level draw averages (`3` draws averaged per molecule across all `1,011` molecules), aggregated into the `469` intact structure groups (fixed inverse-class weights for 27-class macro recall with 768 labels; uniform `1/1011` weights for Qwen L14 Top-10 fractional hit rate):

| Decision | Primary Arm | Mandatory Superiority Comparators (ALL required) | Endpoint |
|---|---|---|---|
| **A1** | `schur_live_3d` | `live_2d`, `schur_frozen_3d`, `schur_gain_3d`, `schur_live_2d_topo` | 768-label 27-class Macro Recall |
| **A2** | `schur_live_3d` | `live_2d`, `schur_frozen_3d`, `schur_gain_3d`, `schur_live_2d_topo` | Qwen2.5-1.5B L14 Top-10 |
| **B1** | `nl_live` (Track B1) | `nl_frozen`, `nl_gain`, `nl_saturated`, `nl_linear_clr`, `nl_rank_matched` | 768-label 27-class Macro Recall |
| **B2** | `nl_live` (Track B1) | `nl_frozen`, `nl_gain`, `nl_saturated`, `nl_linear_clr`, `nl_rank_matched` | Qwen2.5-1.5B L14 Top-10 |

- **95% conditional cluster bootstrap bands:** 4,000 multinomial resamples of the 469 structure groups (`default_rng(20261215)`), common draws across all arms.
- **1-sided paired group sign-flip permutation p-value:** `10,000` Rademacher sign flips across the 469 groups (`default_rng(20261217)`), `p = (1 + #{perm ≥ obs}) / 10001`.
- **Intersection-Union Composite Rule:** For each decision `D ∈ {A1, A2, B1, B2}`, `p_raw(D) = max_{c ∈ comparators} p_c`. Apply Holm–Bonferroni across the 4 decisions (`p_holm4`). **PASS** requires `min_c Δ_c > 0`, `min_c CI_lo_c > 0`, and `p_holm4 < 0.05`. Otherwise record **HONEST NULL** while reporting every individual contrast verbatim.

### Explicit Kill & Honest-Null Conditions
- `schur_live_3d` beats `live_2d` but ties/loses to `schur_live_2d_topo` → no spatial 3D attribution.
- `schur_live_3d` beats `static_k0_3d` but ties/loses to `schur_frozen_3d` → oscillator relaxation helps, no credit to `dK/dt ≠ 0`.
- `schur_live_3d` beats `schur_frozen_3d` but ties/loses to `schur_gain_3d` → global strength scaling explains the effect.
- `nl_live` beats `nl_frozen` and `nl_gain` but ties/loses to `nl_rank_matched` → concentration/sharpening explains the effect, not adaptive neighbor reordering.
- `nl_live` ties/loses to `nl_linear_clr` → no demonstrated need for Bessel nonlinearity.
- Any leakage, baseline parity mismatch against archived M2D-01/M3D-02 decisions, nonfinite value, or violation of Scale-1 free-capital monotonicity on the pilot panel → invalid run; stop and preserve receipts.

### Lean 4 Formal Companion (`lean/LivingMolecule.lean`)
Verify under `lean -DwarningAsError=true` (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, importing `Foundation.Rung0_Substrate.JointCoherenceAscent`):
1. **Orthogonal initialization escape:** At `U = I_n`, symmetric zero-diagonal `K` yields exact tangent gradient `D = K`, `d/dt G = 2μK`, `d/dt A = 2μ‖K‖_F² ≥ 0`, and `d/dt ‖G‖_F² = 0`.
2. **Vector free-capital joint ascent (`vector_free_capital_ascent`):** Exact nonnegative derivative of `ℱ_λ(U, K)` for unit-vector oscillators under projected Nematic-Lohe flow + Foundation's `clrDrift` on positive bonds.
3. **Permutation equivariance & invariant interaction spectra:** Simultaneous updates commute with atom relabeling `σ ∈ Perm(Fin n)`, and `L_f(k)` is invariant under consistent atom permutation and distance-preserving Euclidean isometry.
4. **Rank-matched sharpening conservation:** Permuting a finite weight vector preserves its total mass, squared `ℓ₂` norm, and inverse participation concentration, and leaves inner products unchanged when rank order is preserved.
