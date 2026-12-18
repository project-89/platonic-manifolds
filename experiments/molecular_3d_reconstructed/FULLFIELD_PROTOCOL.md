# M3D-19 · Full-Field Living Coherence Capital & Out-of-Sample Confirmation of Pure 3D Electron-Density Shape

**HYPOTHESIS · 18 December 2026 · single-lock preregistration (Part A mechanistic bridge + Part B prospectively locked fresh-cohort tests)**

[M3D-16](LIVING3D_RESULTS.md), [M3D-17](SCHUR3D_RESULTS.md), and [M3D-18](RECIPROCAL_RESULTS.md) returned clean honest nulls across all twelve preregistered primary decisions on the previously studied 1,011-drug FDA cohort while revealing three concrete physical leads that all point to a single unanswered design question:

1. **The sparse-graph blindfold (M3D-18):** Chopping the dense chemical similarity matrix `S` down to `KNN = 25` top neighbors per row (`representations.blocks`) preceded every historical Coherence Capital bath. Keeping the full unpruned similarity matrix lifted static full-kernel ridge to `33.09%` R768 vs `17.19%` on the sparse squared graph (`+15.90 pp`) and `24.26%` on `sparse_live_2d` (`+8.83 pp`), while unsupervised rigid-rotation geometry (`live_2d` `31.26%`, `schur_d1_3d` `33.60%`) beat every full-kernel ridge arm (`≤ 27.60%`) on Qwen Top-10.
2. **Autonomous living plasticity (M3D-18):** Even inside the sparse graph, autonomous reference-only living CLR (`dK/dt ≠ 0`, `β = 0`) was the sole living-bond arm to lift pharmacology over both its frozen-bond twin (`+0.90 pp`) and `live_2d` (`+0.99 pp`).
3. **Pure 24D LP096 3D electron-density shape (M3D-17):** Isolating pure signed-log electron density `D1` without charge-block dilution peaked at `33.60%` Qwen Top-10 (`+1.75 pp` over `d1_graph`, `+3.01 pp` strict Qwen).

Here we lock **one single protocol, one clean implementation commit, and one sealed execution driver** spanning **Part A** (exact apples-to-apples mechanistic bridge on the archived 1,011-drug cohort) and **Part B** (prospectively locked fresh-cohort evaluations on zero-overlap ChEMBL pharmacology `B1` and zero-overlap `Qwen2.5-7B` + `ZeroNN` named drugs `B2`). Zero hyperparameters, arm definitions, or decision rules may change between Part A and Part B; both execute under the identical locked code and release results together.

**Epistemic boundaries (declared up front):**
- **`PROVEN (Lean 4)`** applies strictly to the five mathematical companion theorems in `lean/FullFieldLattice.lean` (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only) under their stated mathematical premises.
- **`MEASURED (Audited)` / prospectively confirmatory for M3D-19 hypotheses** applies to the four preregistered **Part B** primary decisions (subject to the provenance disclosures in §2.2–§2.3 and conditional resampling inference in §5.2).
- **`PRELIMINARY / EXPLORATORY`** is the ceiling for all **Part A** endpoints (previously studied 1,011-drug cohort), all Part B secondary/exploratory analyses, and outcome-blind structural diagnostics.
- **No neural networks, no backpropagation:** Every physical molecular representation and coupling law is pure coupled-oscillator geometry (`dK/dt ≠ 0`) paired with matched frozen-bond, frozen-rank, and static kernel controls.

---

## 1. Centered Full-Field Living Coherence Capital Physics (Strictly on `tr`)

### 1.1 Genuine Diagonal-One Dense Chemical Field & Spectral Normalization
Historical sparse graphs (`representations.blocks`) zero the diagonal before taking `KNN = 25`. On a dense similarity matrix `S`, zeroing the diagonal shifts every centered eigenvalue downward by one via $H(S - I)H = HSH - H$, collapsing the positive-spectrum participation ratio of `fold 0 draw 0` from `183.50` (`756` positive eigenvalues, `0` negative) down to `29.78` (`130` positive, `637` negative).

For every split `(tr, te)` with `N = |tr|` references and `M = |te|` held-out queries:
- Compute the exact `e7c` similarity matrix `S_raw` (`0.45 * fp4 + 0.25 * fp6 + 0.20 * maccs + 0.10 * rbf(desc)` where descriptor mean/std are computed strictly on `tr`), **preserving unit self-similarity** $S_{ii} = 1$ on `tr` (`S_tt ∈ [0, 1]^{N×N}` symmetric with `diag(S_tt) = 1`; `S_qt ∈ [0, 1]^{M×N}`).
- Let $H = I_N - \frac{1}{N}\mathbf{1}\mathbf{1}^\top$, centered Gram $C = H S_{tt} H$, and spectral scale $s = \|C\|_{\mathrm{op}} = \lambda_{\max}(C) > 0$.
- The dimensionless initial centered operator $C / s = H (S_{tt} / s) H$ has spectral radius `1`, matching the historical normalized adjacency scale while retaining the full centered positive spectrum.

### 1.2 Dense Centered Equilibrium (`full_centered_equilibrium`)
Initialize $U_0 \in (S^{D-1})^N$ (`D = 256`) using the exact `p = 1/2` Coherence Capital solver:
$$U_0 = \mathrm{solve\_coherence\_capital\_lohe}\!\left(\frac{S_{tt}}{s},\; \mathrm{dim}=256,\; p=0.5,\; \mathrm{steps}=400,\; \mathrm{seed}=\mathrm{seed},\; Z_{\mathrm{init}}=\mathrm{init},\; \mathrm{center\_K}=\mathrm{True}\right).$$
Record `final_rel_grad`, `converged`, and `stop_reason` on every split; whenever `converged == False`, report $U_0$ explicitly as a finite-budget equilibrium approximation.

### 1.3 Dense Living Free Coherence Capital & Centered-Alignment CLR (`full_coherence_live`)
Keep every physical molecular coupling strictly positive while driving alignment through centered oscillator fluctuations $V = H U$:
- Fixed self-diagonal $W_{ii} = 1 / s$; for every undirected off-diagonal pair $e = \{i, j\}$ ($i < j$), positive envelope $a_e = S_{ij} / (2 s)$, initial dimensionless amplitude $x_e(0) = 2$, physical bond $W_{ij}(t) = W_{ji}(t) = a_e x_e(t) > 0$ (so $W(0) = S_{tt} / s$ identically).
- Centered pairwise alignment $c_e(U) = \langle V_i, V_j \rangle = \langle (HU)_i, (HU)_j \rangle \in [-1, 4]$.
- Frozen uncentered crowding coefficient from $U_0$:
  $$\lambda = \frac{\langle C / s,\; U_0 U_0^\top \rangle}{\|U_0^\top U_0\|_F^2} > 0,$$
  preserving both the exact initial tangent field of the centered `p = 1/2` equilibrium (including its self-diagonal term) and uncentered anti-collapse crowding (`tr(UᵀU) = N` penalizes rank-1 consensus concentration, whereas centered crowding would vanish at consensus).
- Diagonal-inclusive Free Coherence Capital (with Foundation's maintenance primitive $M_r(x) = \int_1^x \frac{2u}{r R_0(u)}\,du$, $R_0(x) = I_1(x)/I_0(x)$):
  $$\mathcal{F}(U, x) = \frac{1}{2s}\|HU\|_F^2 + \sum_{i < j} a_{ij}\Big[x_{ij}\langle V_i, V_j \rangle - M_r(x_{ij})\Big] - \frac{\lambda}{4}\|U^\top U\|_F^2.$$
- Coupled living dynamics (projected oscillator flow + bulk Bessel CLR):
  $$\dot U = \mu\,\Pi_U\!\Big[H W(t) H U - \lambda U(U^\top U)\Big], \qquad \dot x_{ij} = \eta\Big[R_0(x_{ij})\langle V_i, V_j \rangle - \frac{2 x_{ij}}{r}\Big].$$
- Continuous ascent identity: $\dot{\mathcal{F}} = \mu \sum_i \|\Pi_{u_i} A_i\|^2 + \eta \sum_{i<j} a_{ij} R_0(x_{ij})\big(c_{ij} - M_r'(x_{ij})\big)^2 \ge 0$.
- Guaranteed zero-clipping positivity: because $-1 \le c_{ij} \le 4$ and $0 < R_0(x) < x/2$ (`SettledLattice.R0_lt_half`), $\dot x \ge -\eta(\frac{1}{2} + \frac{2}{r}) x$, giving $x(t) \ge 2 e^{-5t/8} \ge 0.16417 > 0$ at $T = 4$ and guaranteed strict positivity of the explicit midpoint step at $h = 1/8$. No clipping or artificial floor is permitted.
- **Explicit limitation:** Instantaneous background-shift invariance $H(W + c J)H = HWH$ holds at fixed $W$, whereas adding a constant to $S_{tt}$ alters envelopes $a_{ij}$ and can re-enter $H W(t) H$ once amplitudes diverge. We do not claim full-trajectory background invariance.

**Inherited Physical Constants (locked without search from M3D-18):**
`r_clr = 16.0`, `eta = 1.0`, `mu = 1.0`, `x_0 = 2.0`, `horizon T = 4.0`, `steps = 32` simultaneous projected midpoint steps (`64` steps on pilot refinement split `f0d0` of each panel), `CERT_TOL = -1e-11`, `MAX_BISECT = 4`, Float64. (Inherited physical conventions; spectral scaling $s$ removes an arbitrary coupling multiplier, and the system is not advertised as parameter-free.)

### 1.4 Convexity Certification & Synchronized Trajectory Mesh
Using strict convexity of $M_r$ (`SettledLattice.clrCostSlope_strictMonoOn`), every autonomous living or frozen-bond step certifies:
$$D_{\mathrm{lower}}(S, S_+) = (B_+ - B) - \sum_{i<j} a_{ij} M_r'(x_{ij,+})(x_{ij,+} - x_{ij}) \ge -10^{-11},$$
where $B(U, x) = \frac{1}{2s}\|HU\|_F^2 + \sum_{i<j} a_{ij} x_{ij} \langle (HU)_i, (HU)_j \rangle - \frac{\lambda}{4}\|U^\top U\|_F^2$, alongside strict positivity $x_{ij,+} > 0$ and finiteness. If either `full_coherence_live` or `full_coherence_frozen` bisects any physical subinterval (up to depth 4 preserving horizon `T`), synchronize both genuine trajectories onto the common refined physical time mesh before constructing the trajectory-level prescribed-`K` controls (`gain`, `rank0`, `frozrank`). Prescribed controls carry external work and are recorded with net external work accounting rather than certified as autonomous ascent.

### 1.5 Exact Inductive Dense Query & Leave-One-Out Reference Insertion
To avoid the three `center_K=True` insertion traps in `coherence_capital.py`, center cross-kernels explicitly once and pass them into an immutable bath with `Z_anchors = U_T`, `C_cov = U_Tᵀ U_T`, `gamma_self = N λ`, `I_phi = I_phi(0) = <C/s, U_0 U_0ᵀ>`, and **`center_K = False`**:
- Held-out query rows (`q ∈ te`):
  $$k_q = \frac{s_q - \bar s_q \mathbf{1}^\top - \mu_S^\top + \bar S \mathbf{1}^\top}{s},$$
  where $\mu_S = \frac{1}{N} S_{tt} \mathbf{1}$ and $\bar S = \frac{1}{N^2}\mathbf{1}^\top S_{tt}\mathbf{1}$ depend strictly on `tr`.
- Self-excluded reference rows (`i ∈ tr`), exact leave-one-out centering:
  $$k_{ii}^{\mathrm{LOO}} = 0, \qquad k_{ij}^{\mathrm{LOO}} = \frac{N}{s(N - 1)}\!\left(C_{ij} + \frac{C_{ii}}{N - 1}\right) \quad (j \ne i).$$
Use the identical insertion operator across `full_centered_equilibrium`, `full_coherence_live`, `full_coherence_frozen`, `full_coherence_gain`, `full_coherence_rank0`, `full_coherence_frozrank`, and `full_coherence_frozrank_tieavg`, with zero anchor drift, zero inter-query drift, and zero extra query CLR.

---

## 2. Three Locked Cohorts & Strict Provenance Disclosures

### 2.1 Part A — Archived 1,011-Drug FDA Bridge (`PRELIMINARY / EXPLORATORY`)
Exact archived 1,011-drug cohort (`r3d_v1_1_cohort_dataset.json`, `27` ATC-2 classes, `469` structure groups), exact `15` historical splits (`5` folds × `3` draws, `N = 768`), archived conformers (`r3d_v1_1_best_conformers.json`), archived M3D-17 `d1_3d` / `d1_graph` / nuisance features (`schur3d01/features.json.gz`), archived `Qwen2.5-1.5B L14` and `ZeroNN` targets. Verify exact bit/float parity of `sparse_live_2d`, `sparse_fixed_2d`, `sparse_autonomous`, `sparse_d1_3d`, and `static_kridge_full_*` against archived M3D-17/M3D-18 receipts.

### 2.2 Part B1 — Fresh ChEMBL Pharmacology Cohort (Prospectively Locked)
Deterministic, strictly outcome-blind derivation from cached ChEMBL drug pages `chembl_drugs_p0..p3.json`:
1. Apply `protonation_engine_v1_1.standardize_for_protonation` to every ChEMBL record carrying `canonical_smiles` and non-empty `atc_classifications`.
2. Require at least one carbon atom (`Z = 6`), all heavy atoms inside the 10-element LP096 set `{H, C, N, O, F, P, S, Cl, Br, I}`, and `4 ≤ n_heavy ≤ 50`.
3. Exclude every record whose `molecule_chembl_id` OR standardized `ik14` appears in the 1,011-drug historical cohort.
4. Group remaining records by standardized `ik14`, union **all** ATC-2 prefixes (`code[:3]`) across every record sharing that `ik14`, and retain strictly unambiguous single-ATC2 parent groups (`len(atc2_set) == 1`). Within each parent group, pick the canonical representative preferring single-fragment raw SMILES (`"." not in raw_smiles`), then smallest numeric ChEMBL ID.
5. Exclude every standardized `ik14` appearing in `results/molecular_2d_orientation/panel/panel.json` (checking both recorded `ik14` and `standardize_for_protonation`-derived `ik14`).
6. Run the locked deterministic pH 7.4 + MMFF94s feasibility + converged-conformer filter (§3.1) **before any outcome evaluation**, logging and excluding any molecule lacking a converged MMFF94s conformer.
7. Retain ATC-2 classes with `≥ 10` eligible molecules, order rows deterministically by `ik14`, form union-find connected components on `{same ik14, shared ≥2-ring Murcko scaffold, ECFP4 Tanimoto ≥ 0.40}`, and assign `5` folds via historical `grouped_folds` (`seed = 20261214`).
8. Use **all available references per fold** (`N_f = |{i : fold[i] ≠ f}|`, provisional `287–288`), with `3` seeded initializations (`seed = 20261214 + 5*draw + fold`) and paired arm comparisons. Fail closed if any fold has `N_f ≤ 256` or omits any retained class.

**Disclosed provenance limits (B1):** Pre-embedding audit gives `359` molecules across `19` ATC-2 classes (`243` structure groups, `0` historical `ik14` overlap, `0` B2 `ik14` overlap). However, `224/359` ChEMBL IDs appeared in M2D-01's supplementary unlabeled structure inventory, and `27` multi-ring scaffolds overlap with the 1,011 cohort (`39` rows) while `37` overlap with B2 (`57` rows). Independent internal 5-fold CV has zero within-study leakage, but B1 cannot be described as completely novel scaffold families never seen anywhere in the broader program.

### 2.3 Part B2 — Fresh Named-Drug Language & 3D Shape Cohort (Prospectively Locked)
Deterministic, strictly outcome-blind derivation from `results/molecular_2d_orientation/panel/panel.json` (`1,162` drugs, `0` historical `ik14` overlap):
1. Preserve panel row order. Require carbon, 10-element LP096 set, `4 ≤ n_heavy ≤ 50`, and exact agreement between panel `ik14` and `standardize_for_protonation`-derived `ik14` (quarantining standardized-parent mismatches pre-embedding).
2. Run the locked deterministic pH 7.4 + MMFF94s feasibility + converged-conformer filter (§3.1) **before any outcome evaluation**, logging and excluding any molecule lacking a converged MMFF94s conformer.
3. Build union-find connected components on `{same ik14, shared ≥2-ring Murcko scaffold, ECFP4 Tanimoto ≥ 0.40}`, assign `5` folds via `grouped_folds` (`seed = 20261214`), and draw `N = 768` references per fold across `3` draws (`seed = 20261214 + 5*draw + fold`). Fail closed if any fold has `< 768` available references or target chart rank `< 256`.
4. **Fresh independent language targets (strictly rebuilt on fresh `tr`, zero reuse of archived `charts.npz` or historical `0..767` rows):**
   - `qwen`: `results/molecular_2d_orientation/qwen.npz["states"][768:]` filtered to B2 indices, flattened to `(n_B2, 21504)` float64 (`Qwen2.5-7B` block-7, 6 subject token positions). Center on `tr`, compute 256D PCA via dual `768×768` reference Gram, normalize centered candidates in native space before projection, fit rigid Procrustes `rotate`, and score fractional tied-rank Top-10 over the full held-out fold.
   - `zeronn`: `results/molecular_2d_orientation/features/features.npz["atlas"]` filtered to B2 indices, `(n_B2, 1024)` float64. Center on `tr`, compute 256D PCA, normalize *after* projection (matching the `molecular_2d_orientation` convention; explicitly disclosed as distinct from Qwen's native-radius convention).
5. **Three locked Q10 reporting views on B2:**
   - **Primary `qwen`:** all held-out queries competing against the full held-out fold.
   - **Locked secondary `strict_qwen`:** queries whose recorded USAN `stem` appears zero times anywhere in the complementary reference fold (full held-out fold competition; `321` provisional queries).
   - **Locked secondary `strict_spell_qwen`:** identical subset after reference-only boundary-aware character 1–3 gram spelling subtraction scaled by mean native reference radius (candidate names never enter chemical predictors; explicitly marked as privileged diagnostic target adjustment). Plus descriptive generic-scaffold + stem-disjoint subset (`~203` queries).

**Disclosed provenance limits (B2):** Pre-embedding audit gives `1,149` molecules (`813` structure groups, `468` USAN stems, `919+` references per fold). This panel was previously used in a different paired-anchor correspondence experiment (`I5E`); B2 is prospectively confirmatory for M3D-19's newly locked internal-CV full-field and 3D-density hypotheses rather than a newly downloaded external database.

---

## 3. Deterministic 3D `D1` Extraction & Arm Matrix

### 3.1 Pure 24D LP096 Electron-Density `D1` (`3D` vs Matched Bond-Length `Graph`)
Match `r3d_v1_1_physics.py` and the archived-best-conformer convention with strictly deterministic iteration budgets (zero wall-clock timeouts, zero external OpenBabel fallback, zero unconverged rescue):
- RDKit `2025.09.1`, `protonation_engine_v1_1` at pH 7.4, first enumerated explicit stereoisomer (`enumerate_explicit_stereoisomers_v1_1`), explicit hydrogens.
- `ETKDGv3`, `24` conformers, `randomSeed = 42`, `numThreads = 1`, `useSmallRingTorsions = True`, `useMacrocycleTorsions = True`, `maxIterations = 120`, `pruneRmsThresh = -1.0` (no wall-clock `timeout`), with deterministic retries (`useRandomCoords = True`, then basic DG 12 attempts `maxIterations = 80`).
- `MMFF94s`, dielectric `78.4`, strict charge conservation `|sum(q) - q_formal| ≤ 1e-2`, `600` iterations + one further `600`-iteration retry if `ret == 1`. Retain strictly converged conformers (`ret == 0`, finite energy) and select minimum energy with deterministic conformer-ID tie-break.
- Compute pure 24D LP096 living neutral-atom electron-density spectrum on `K_GRID = geomspace(0.3, 6.0, 24)` using the smooth signed-log continuation from M3D-17:
  $$P(k) = \frac{\sum_{i,j} f_i(k) f_j(k) \operatorname{sinc}(k d_{ij})}{(\sum_i f_i(0))^2}, \qquad D_1(k) = \log s_Z + \operatorname{asinh}\!\left(\frac{P(k)}{2 s_Z}\right), \qquad s_Z = \left(\sum_i f_i(0)\right)^{-2},$$
  without computing `D2` partial-charge blocks. Compute matched `d1_graph` identically using `build_bond_length_graph_matrix` (identical atom order, hydrogen inventory, and form factors).
- Residualize strictly on `tr` via M3D-17's 9-covariate `TrainOnly2DSizeResidualizer` (with log expansion and stabilized projection), row-L2-normalize to `B`, and fuse with base coordinates `Z` via parameter-free Schur-product kernel $K_{\mathrm{Schur}} = (Z Z^\top) \odot \frac{1 + B B^\top}{2}$ (reference-centered KPCA for language; uncentered 10-NN for class recall). Construct `d1_sham` via reference-only cyclic derangement of `B_tr` (`default_rng([seed, 302])`).
- **Scope note:** This establishes spatial specificity of the LP096-weighted 3D pair-distance spectrum over the matched bond-length graph; it does not isolate LP096 atomic form factors from generic point-atom scattering.

### 3.2 Complete Arm Matrix (`28` Core Arms across A, B1, B2 + `5` Part-A Bridge Extras)
| Family | Arms | Role |
|---|---|---|
| Historical sparse (`2`) | `sparse_live_2d`, `sparse_fixed_2d` | Exact historical query-adaptive & fixed top-25 baselines |
| Sparse reference CLR (`2`) | `sparse_autonomous`, `sparse_autonomous_frozen_k` | Direct replication of M3D-18 sparse autonomous lead |
| Dense construction (`2`) | `full_degree_fixed`, `full_centered_equilibrium` | Separate top-25 removal (diag-0 degree norm) from centered diag-1 equilibrium |
| Dense living CLR (`2`) | `full_coherence_live`, `full_coherence_frozen` | Matched `T = 4` centered-alignment living vs frozen-bond continuation |
| Dense causal controls (`4`) | `full_coherence_gain`, `full_coherence_rank0`, `full_coherence_frozrank`, `full_coherence_frozrank_tieavg` | Trajectory-level Frobenius gain, initial bond order, shadow rank order (+ tie-avg sensitivity) |
| Sparse pure `D1` Schur (`3`) | `sparse_d1_3d`, `sparse_d1_graph`, `sparse_d1_sham` | Direct out-of-sample replication of M3D-17 pure `D1` on `sparse_live_2d` |
| Dense pure `D1` Schur (`3`) | `full_d1_3d`, `full_d1_graph`, `full_d1_sham` | Combination of pure `D1` with `full_coherence_live` |
| Direct full-field static (`2`) | `static_nw_full`, `static_profile_full` | Dense full-field affinity smoothing & centered-profile PCA/Procrustes/10-NN |
| Full-kernel ridge (`4`) | `static_kridge_full_{g001,g01,g1,g10}` | Unpruned diagonal-1 centered E7c kernel ridge (`γ = m · tr(C)/N`) |
| Coordinate ridge (`4`) | `static_ridge_bath_{g001,g01,g1,g10}` | Same `full_coherence_live` bath coordinates with non-rigid ridge readout |
| Part-A extras (`5`) | `full_centered_diag0_eq`, `static_kridge_b_{g001,g01,g1,g10}` | Diagonal-zero spectral-cliff diagnostic & M3D-18 sparse-squared bridge |

---

## 4. Physical Mechanism Diagnostics (Outcome-Blind, Logged on Every Split)

Record on every split and cohort:
- `full_centered_equilibrium` final relative gradient, convergence flag, stop reason, raw & centered participation ratio, `||ū||²`.
- `full_coherence_live` vs `full_coherence_frozen`: certified step monotonicity (`all_certified`, `min_D_lower`, bisection counts), pilot 32-vs-64 refinement discrepancies (`max|ΔU|`, `max|Δx|`, `max|ΔG|`), min/max dimensionless amplitudes `x(T)` (verifying `x(T) ≥ 0.16417`), fraction of edges growing / falling below `0.5 × w_0` / above stationary threshold `c > 0.25`, effective degree `(∑_j W_{ij})² / ∑_j W_{ij}²`, bond weight share & rank changes inside original top-25 / ranks 26–100 / ranks 101+, relative bond displacement before & after global gain removal, live-vs-shadow edge-order disagreement, centered effective-force norm ratios across prescribed controls, external work accounting on prescribed controls, and insertion-Gram displacement.

---

## 5. Four Preregistered Primary Decisions on Part B (`m = 4` Holm–Bonferroni, `α = 0.05`)

All four primary confirmatory decisions live exclusively on **Part B** (zero-overlap fresh cohorts):

| Gate | Cohort & Endpoint | Primary Arm | Mandatory Comparators (ALL required) |
|---|---|---|---|
| **G1 — Dense Chemical Geometry** | **Part B1** Macro Recall | `full_centered_equilibrium` | `sparse_fixed_2d`, `full_degree_fixed` |
| **G2 — Full-Field Adaptive Reordering** | **Part B1** Macro Recall | `full_coherence_live` | `full_coherence_frozen`, `full_coherence_gain`, `full_coherence_rank0`, `full_coherence_frozrank` |
| **G3 — Unshrunk Rigid Language Retrieval** | **Part B2** Qwen2.5-7B Top-10 | `full_coherence_live` | All 4 `static_kridge_full_*` AND all 4 `static_ridge_bath_*` (`8` comparators) |
| **G4 — Out-of-Sample 3D Spatial Specificity** | **Part B2** Qwen2.5-7B Top-10 | `sparse_d1_3d` | `sparse_live_2d`, `sparse_d1_graph`, `sparse_d1_sham` |

**Attribution & Power Disclosures (locked up front):**
- For **G1**, attribute improvement specifically to removing sparsification only if the isolated contrast `full_degree_fixed − sparse_fixed_2d` is also positive; otherwise G1 establishes the advantage of the *centered diagonal-one dense* construction.
- For **G2**, under B1's provisional sample (`359` drugs, `243` structure groups, `n_eff ≈ 316.5` independent-weighted / `117.6` conservative within-group), illustrative 80% power MDE at the first Holm threshold is `2.45–4.02 pp` at 2% discordance and `3.87–6.35 pp` at 5% discordance. Accordingly, **G2 tests whether unblindfolding the bath yields a substantial adaptive reordering gain**; a null result on G2 cannot exclude sub-2 pp adaptive effects.
- **Locked Secondary Analyses (cannot rescue failed primary gates):** (i) B2 `full_coherence_live` vs `{frozen, gain, rank0, frozrank}` (higher power `n ≈ 1,149`), (ii) B2 `full_d1_3d` vs `{full_coherence_live, full_d1_graph, full_d1_sham}` and dense×3D interaction `(full_d1_3d − full_d1_graph) − (sparse_d1_3d − sparse_d1_graph)`, (iii) B2 `strict_qwen`, `strict_spell_qwen`, generic-scaffold+stem-disjoint subset, and `zeronn`, (iv) B1 `full_coherence_live` vs `static_kridge_full_*` / `static_nw_full` / `static_profile_full` and `sparse_autonomous` vs `sparse_autonomous_frozen_k`, (v) B1 balanced swaps, B2 Top-1 & mean cosine, and (vi) the entire **Part A** (1,011-drug) mechanistic bridge.

### 5.2 Paired Structure-Group Inference
Identical across Part A, B1, and B2 with independent predeclared cohort seed streams (`A`: boot `20261215`, perm `20261217`; `B1`: boot `20261219`, perm `20261221`; `B2`: boot `20261223`, perm `20261225`):
- Average the `3` draws within each molecule before aggregating over intact structure groups (`1/(C n_c)` per molecule for macro recall; `1/n` for Top-10 retrieval).
- Preserve full same-fold competition and exact fractional tied-rank scoring.
- Common `4,000` group-bootstrap resamples (paired 95% percentile CI) and `10,000` paired group sign flips (one-sided `p = (1 + #{perm ≥ obs}) / (1 + 10000)`).
- Composite gate p-value $p_g = \max_j p_{gj}$ across all mandatory comparators; one Holm–Bonferroni step-down family over `m = 4` gates (`p_holm4`). **PASS** requires `min_j Δ_j > 0`, `min_j CI_lo_j > 0`, and `p_holm4 < 0.05`.
- Inference is conditional on fitted reference baths and shared folds; repeated draws do not multiply independent sample size.

---

## 6. Lean 4 Formal Companion & Explicit Kill Conditions

`lean/FullFieldLattice.lean` (`0 sorry`, `-DwarningAsError=true`, `#print axioms ⊆ [propext, Classical.choice, Quot.sound]`):
1. `centered_full_field_geometry`: $H^2 = H$, $H\mathbf{1}=0$, centered alignment identity $\langle HWH, UU^\top\rangle = \langle W, (HU)(HU)^\top\rangle$, instantaneous background-shift invariance $H(W + c J)H = HWH$, and diagonal-shift identity $H(S - I)H = HSH - H$.
2. `centered_clr_positive`: unit-row centered alignment bounds $-1 \le c_{ij} \le 4$, continuous exponential lower bound $x(t) \ge x(0) e^{-\eta(1/2 + 2/r)t} > 0$ using `SettledLattice.R0_lt_half`, and strict midpoint step positivity at $h = 1/8$.
3. `centered_weighted_free_capital_ascent`: exact continuous derivative of the diagonal-inclusive centered free capital $\dot{\mathcal{F}} = \mu\sum_i \|\Pi_{u_i} A_i\|^2 + \eta\sum_e a_e R_0(x_e)(c_e - M_r'(x_e))^2 \ge 0$.
4. `certified_full_field_step_ascent`: terminal-slope convexity lower bound $D_{\mathrm{lower}} \le \Delta \mathcal{F}$ and accumulated tolerance trajectory bound.
5. `centered_inductive_schur_geometry`: centered Schur/tensor Gram representation, background invariance of inductive centered cross-kernels, and exact leave-one-out self-excluded centering identity.

### Explicit Kill Conditions
- **Invalidity:** Any held-out leakage into reference scaling/centering/adaptation, failed input SHA-256 verification, failed historical Part-A parity, nonfinite state, nonpositive living amplitude, uncertified living step, rank `< 256`, or non-deterministic replay invalidates the run (preserve failed receipt; zero outcome-driven retuning).
- **Scientific falsification:** Failure of G1–G4 against their mandatory comparators closes the corresponding claim on these fresh cohorts cleanly as **HONEST NULL** without post-hoc hyperparameter tuning.
