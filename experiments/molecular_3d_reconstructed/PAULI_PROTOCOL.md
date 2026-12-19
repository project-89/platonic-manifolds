# M3D-20 Preregistration Protocol — Pauli-Screened Coherence Capital & Lateral-Inhibition Dynamics Across Three Disjoint Chemical Domains

**Study ID:** `M3D-20` (`pauli01`)  
**Evidence Tier:** `HYPOTHESIS` (prospectively locked protocol prior to scoring any fresh C1, C2, or C3 outcomes)  
**Co-Design Review:** Incorporates all mathematical, statistical, living-dynamics, and cohort-integrity corrections from Astra Stage-1 Co-Design (read-only, outcome-blind, repo `HEAD` `42d702c414a33dcb5b18b803d02aa6790b27a3aa`).  
**Scope & Philosophy:** Pure coupled-oscillator physics, mathematics, and geometry — zero neural networks, zero backpropagation, zero supervised labels inside the geometric representation, and a living coupled-oscillator lattice ($\dot{K}_e \neq 0$) evaluated alongside matched frozen, shadow, gain, and rank controls.

---

## 1. Scientific Motivation & Exact Mathematical Law

Across `M3D-16` through `M3D-19` (`16` consecutive preregistered honest nulls), every unscreened attractive Coherence Capital / Nematic Lohe bath ($C_p(Z) = I_\phi \cdot \mathrm{PR}^p$, spectrahedron maximizer $G^* \propto K_+$) trailed full-map Kernel Ridge by `6–13 pp` on pharmacology and degraded sharply when removing the sparse top-25 neighbor cutoff (`M3D-19 G1 = -7.07 pp`). Because quadratic Frobenius crowding ($-\frac{\lambda}{2}\|G\|_F^2$) leaves spectral eigenvalues linear ($\lambda_m \mapsto \lambda_m$), dense redundant chemical clusters overwhelm rarer distinct families.

### 1.1 Spectrally Saturating Free-Capital Law (Pauli-Exclusion Analogy)

We define a **spectrally saturating free-capital functional** (a mathematical Pauli-exclusion / lateral-inhibition analogy; no literal microscopic derivation of fermionic exclusion or Coulomb interaction is claimed) over symmetric positive-semidefinite operator states $0 \preceq G \prec I$ coupled to any symmetric interaction matrix $K \in \mathrm{Sym}(N)$ with screening temperature $\gamma > 0$:

$$\Psi_\gamma(G, K) \;=\; \mathrm{Tr}(K G) \;+\; \gamma\Big[\mathrm{Tr}(G) + \log\det(I - G)\Big], \qquad 0 \preceq G \prec I.$$

**Core mathematical properties (formally verified in `lean/PauliScreenedLattice.lean`, `0 sorry`, axiom allowlist `[propext, Classical.choice, Quot.sound]`):**
1. **Unique global maximizer (`scalar_screened_max`, `screened_global_max`):** For every symmetric $K$ (including indefinite $K$) and $\gamma > 0$, $\Psi_\gamma(\cdot, K)$ achieves its unique global maximum on $0 \preceq G \prec I$ at
   $$G^*(K) \;=\; K_+(K_+ + \gamma I)^{-1} \;=\; I - \gamma(K_+ + \gamma I)^{-1} \;\in\; [0, I),$$
   where $K_+ = Q\,\mathrm{diag}(\max(\lambda_m, 0))\,Q^\top$ is the positive spectral part of $K$. (The scalar and matrix proofs establish strict optimality and uniqueness directly via positive-definite congruence and log-determinant bounds without separately formalizing a global Hessian bound.)
2. **Supporting inequality, cocoercivity & Lipschitz gradient (`screened_gradient_lipschitz`):** The reduced equilibrium potential
   $$\Phi^*_\gamma(K) \;=\; \max_{0 \preceq G \prec I} \Psi_\gamma(G, K) \;=\; \sum_{\lambda_m > 0}\!\left[\lambda_m - \gamma\log\!\left(1 + \frac{\lambda_m}{\gamma}\right)\right]$$
   satisfies the exact convex supporting inequality $\Phi^*_\gamma(K_2) - \Phi^*_\gamma(K_1) \ge \mathrm{Tr}(G^*(K_1)(K_2 - K_1))$ and global $(1/\gamma)$-Lipschitz cocoercivity of $G^*(K)$ in Frobenius norm across arbitrary Hermitian pairs (including across zero-eigenvalue crossings).
3. **Zero-eigendecomposition lateral-inhibition oscillator dynamics (`charge_energy_decay`, `charge_ridge_identity`):** For PSD $K \succeq 0$ and any query similarity vector $k_q \in \mathbb{R}^N$, the induced screening charge $u_q^* = (K + \gamma I)^{-1} k_q$ is the unique global minimizer of the strictly convex inhibitory free energy $E_q(u) = \frac{1}{2}u^\top (K + \gamma I) u - k_q^\top u$ and the unique exponential attractor of the overdamped linear coupled-oscillator relaxation
   $$\dot{u}_q \;=\; -(K + \gamma I)\,u_q + k_q, \qquad \frac{d E_q}{dt} = -\|\dot{u}_q\|_2^2 \le 0.$$
   Reference sites obey the identical equation $U_{\mathrm{ref}} = (K + \gamma I)^{-1} K = G^*(K)$. Under positive-definite $K \succ 0$ (`charge_ridge_identity`), exact charge/whitened Gram identities and ridge equivalence hold; for singular double-centered $C_{tt}$ (which has an exact constant null mode), linear target readout with training-mean intercept reproduces centered kernel ridge on the active subspace (verified numerically in `test_pauli.py`).
4. **Stronger off-diagonal half-bound (`screened_entry_half_bound`):** Because $0 \preceq G^* \prec I$, applying $(e_i \pm e_j)^\top G^* (e_i \pm e_j) \ge 0$ and $(e_i \pm e_j)^\top (I - G^*)(e_i \pm e_j) > 0$ yields the strict off-diagonal bound
   $$|G^*_{ij}(K)| \;<\; \frac{1}{2} \qquad (\forall\, i \neq j).$$
5. **Living Pauli-CLR Joint Coherence Ascent (`screened_clr_positive`, `screened_clr_ascent`):** Parametrizing symmetric edge couplings $K_{ii} = 1$, $K_{ij}(x) = a_e x_e$ ($a_e = S_{ij} > 0$, $x_e(0) = 1$, each unordered pair $e=(i,j)$ counted once) under continuous-time CLR driven by the instantaneous screened equilibrium $G^*_{ij}(K(x))$,
   $$\dot{x}_e \;=\; \eta\left[R_0(x_e)\,G^*_{ij}(K(x)) - \frac{2 x_e}{r}\right],$$
   the reduced free coherence capital $F^*_{\mathrm{PS}}(x) = \frac{1}{2}\Phi^*_\gamma(K(x)) - \sum_e a_e U_r(x_e)$ (with $U_r(1)=0$, $U'_r(x) = 2x / (r R_0(x))$) satisfies:
   $$\frac{d F^*_{\mathrm{PS}}}{dt} \;=\; \eta\sum_e a_e R_0(x_e)\Big(G^*_{ij}(K(x)) - U'_r(x_e)\Big)^2 \;\ge\; 0,$$
   strict positivity $x_e(t) \ge x_e(0)\exp\!\big(-\eta(\tfrac{1}{4} + \tfrac{2}{r})t\big) > 0$ proved purely from $x_e(0) > 0$ via first-zero exclusion + Grönwall (using $|G^*_{ij}| < 1/2$ and $R_0(x) < x/2$), and the **exact zero-quadrature convexity step certificate**:
   $$F^*_{\mathrm{PS}}(x^{t+1}) - F^*_{\mathrm{PS}}(x^t) \;\ge\; \sum_e a_e\Big[G^*_{ij}(K_t) - U'_r(x_e^{t+1})\Big]\big(x_e^{t+1} - x_e^t\big).$$

### 1.2 Explicit Mathematical Qualifications (Recorded Up Front)

1. **PSD boundary:** Zero-eigendecomposition Cholesky applies strictly to PSD $K$; when living $K(t)$ goes indefinite, forming $K_+$ is a genuine spectral operation whose cost and negative spectral mass are logged explicitly.
2. **Charge vs. Whitened Grams:** Charge coordinates $U = G^*$ satisfy $U U^\top = (G^*)^2$ (applying the screening filter twice at the Gram level), whereas whitened coordinates $Z = K_+^{1/2}(K_+ + \gamma I)^{-1/2}$ satisfy $Z Z^\top = G^*$; their `10-NN` and rigid-alignment predictions legitimately differ and both are evaluated.
3. **Ridge equivalence boundary:** Classical centered kernel ridge (`reciprocal_transfer.py`) double-centers both kernel blocks, subtracts the training target mean, and restores the intercept. Exact identity holds only under matched centering and intercept conventions; uncentered `pauli_charge_g1` is a distinct estimator.

---

## 2. Locked Operators, Zero-Knob Scaling & Living Dynamics

### 2.1 Base Chemical Kernel & Equipartition Scale

Every cohort uses the historical dense `E7c` similarity matrix with strictly reference-only descriptor standardization (zero leakage from held-out queries):
$$S \;=\; 0.45\,T_4 + 0.25\,T_6 + 0.20\,T_{\mathrm{MACCS}} + 0.10\,R_{\mathrm{RBF}}, \qquad \mathrm{diag}(S_{tt}) = 1.$$

- **Zero-tuned-parameter equipartition scale:** $\gamma_0 = \mathrm{Tr}(S_{tt}) / N = 1.0$ (exact amplitude covariance under $(S, k_q) \mapsto (cS, ck_q)$; not sample-size invariant for dense common modes, so every split logs $\lambda_{\max}/\gamma_0$, $\mathrm{Tr}(G^*)/N$, and $\mathrm{Tr}((G^*)^2)/N$).
- **Primary representation (`pauli_charge_g1`):** Single float64 Cholesky solve of $(S_{tt} + \gamma_0 I)$ giving $U_{\mathrm{ref}} = S_{tt}(S_{tt} + \gamma_0 I)^{-1} = G^*(S_{tt})$ and $u_q = (S_{tt} + \gamma_0 I)^{-1} k_q$, retaining signed coordinates and row-normalizing only where required by the readout (`10-NN` cosine and rigid alignment chart).
- **Secondary Pauli-Screened operators (all locked pre-run):**
  - `pauli_charge_centered`: double-centered $C_{tt} = H S_{tt} H$ and inductive $C_{qt} = S_{qt} - \bar{s}_q - \bar{s}_t + \bar{s}$ with $\gamma_c = \mathrm{Tr}(C_{tt})/N$, solving $(C_{tt} + \gamma_c I)$ (zero null-mode hazard).
  - `pauli_whitened`: $Z_{\mathrm{ref}} = Q \sqrt{\lambda_+ / (\lambda_+ + \gamma_0)}$, $Z_q = k_q Q / \sqrt{\lambda_+ (\lambda_+ + \gamma_0)}$ discarding eigenvalues $\le 10^{-10}\lambda_{\max}$.
  - `pauli_whitened_centered`: identical whitened construction on $C_{tt}, C_{qt}$ with $\gamma_c = \mathrm{Tr}(C_{tt})/N$, explicitly dropping the exact centered null direction ($\le 10^{-10}\lambda_{\max}$).
  - `pauli_sparse_g1`: Pauli-screened charge on the PSD-shifted historical sparse top-25 normalized graph $K_{\mathrm{sp}} = I + K^{\mathrm{norm}}_{\mathrm{sp}}$ ($\gamma_0 = \mathrm{Tr}(K_{\mathrm{sp}})/N = 1.0$) with sparse query block $k_q^{\mathrm{sp}}$, directly testing **dense vs. sparse under identical Pauli screening**.

### 2.2 Living Pauli-CLR (`dK/dt ≠ 0`) & Fixed-Drive Probe Convention

- **Outcome-independent criticality prescription (frozen once from $K_0 = S_{tt}$):**
  $$q_{0.95} \;=\; Q_{0.95}\!\big\{G^*_{0,ij} > 0 : i < j,\ a_e > 0\big\}, \qquad r \;=\; \frac{2 x_0}{R_0(x_0)\,q_{0.95}}, \qquad x_0 = 1.0.$$
  This places the finite-amplitude initial growth boundary $G^*_{0,ij} > 2x_0/(r R_0(x_0))$ at the 95th percentile of positive screened alignments (`r` and $\gamma_0$ remain strictly constant during evolution so no extra derivative terms enter $\dot{F}^*_{\mathrm{PS}}$).
- **Integrator & certification:** Projected midpoint integration with $\eta = 2.0$, horizon $T = 4.0$, base `STEPS = 32` (`dt = 0.125`), deterministic step halving (up to `MAX_BISECT = 8`) whenever positivity ($x_e > 0$) or the convexity ascent lower bound $D_{\mathrm{lower}} \ge -10^{-12}$ fails. Pilot split (`C1`, `C2 f0`, `C3 f0`, `Part A f0d0`) also runs `REFINE_STEPS = 64` to record `dK`, `dx`, `dG`, and `dF` discretization error, plus continuous-time ODE verification of `pauli_charge_g1` against Cholesky (`max |u_ode - u_chol|`).
- **Fixed-drive external probe convention:** Because living $K_T$ can develop negative eigenvalues, every living and control arm evaluates both reference and query states by applying the evolved screened bath operator to the **exact same original inputs**:
  $$B_T \;=\; (K_T^+ + \gamma_0 I)^{-1}, \qquad U_T^{\mathrm{probe}} \;=\; B_T K_0, \qquad u_q^{\mathrm{probe}} \;=\; B_T k_q^0.$$
  At $t = 0$, $(U_0^{\mathrm{probe}}, u_q^{\mathrm{probe}}) \equiv (U_{\mathrm{ref}}, u_q)$ recovers static `pauli_charge_g1` identically.
- **Five mandatory synchronized-mesh causal controls:**
  1. `pauli_frozen`: static $K_0$ ($x \equiv 1$, identical to `pauli_charge_g1`).
  2. `pauli_shadow_clr`: shadow bond trajectory driven throughout by frozen initial $G^*_0$.
  3. `pauli_gain_ctrl`: uniform scalar gain $x_e = \bar{g}_T$ matched to the live off-diagonal Frobenius norm $\|W_T^{\mathrm{off}}\|_F / \|W_0^{\mathrm{off}}\|_F$.
  4. `pauli_rank0_ctrl`: live final bond multiset $\{w_{e,T}\}$ assigned by initial edge rank $w_{e,0}$ (deterministic tie-break marks).
  5. `pauli_frozrank_ctrl` (+ `pauli_frozrank_tieavg`): live final bond multiset assigned by shadow final edge rank $w_{e,T}^{\mathrm{shad}}$ (deterministic marks and exact tie-averaged variant).
- **Exploratory secondary living arm (`pauli_subkernel_live`, non-primary):** PSD-preserving sub-kernel mixture $K(x) = \sum_{\ell=1}^4 a_\ell x_\ell B_\ell$ over the four PSD `E7c` channels ($T_4, T_6, T_{\mathrm{MACCS}}, R_{\mathrm{RBF}}$) with exact per-node drive $c_\ell = \frac{1}{2N}\mathrm{Tr}(G^*(K) B_\ell)$, $\eta = 0.5$, median-drive critical scale $r_{\mathrm{sub}} = 2 / (R_0(1)\,\mathrm{median}(c_0))$, and identical fixed-original-drive external probe $U_T^{\mathrm{probe}} = K_0 (K_T + \gamma_0 I)^{-1}$, $u_q^{\mathrm{probe}} = (K_T + \gamma_0 I)^{-1} k_q^0$.
- **Logged living physics diagnostics:** Exact certification status, bisection count, $\Delta F^*_{\mathrm{PS}}$, $\min x_e(T)$ vs. analytical floor $\exp(-\eta(1/4 + 2/r)T)$, negative spectral mass $\sum_{\lambda < 0} |\lambda|$, positive-projection displacement $\|K_T - K_T^+\|_F / \|K_T\|_F$, post-gain bond displacement, live–shadow edge Spearman $\rho$, and probe-Gram relative displacement $\|U_T^{\mathrm{probe}} (U_T^{\mathrm{probe}})^\top - (G^*_0)^2\|_F / \|(G^*_0)^2\|_F$.

### 2.3 Complete Baseline Arms

In addition to all Pauli-Screened and living/control arms above, every cohort evaluates:
- `raw_sim_10nn`: direct unscreened similarity $S_{qt}$ (for `10-NN` / similarity readout).
- `unscreened_profile`: raw similarity rows $(S_{tt}, S_{qt})$ as unscreened dense profiles (for cosine `10-NN` and rigid alignment).
- `sparse_live_2d` and `sparse_fixed_2d`: exact historical top-25 living/fixed Coherence Capital baths (`M2D-01`/`M3D-19`).
- `full_centered_equilibrium`: M3D-19's unscreened dense centered Coherence Capital equilibrium.
- `static_nw_full`: raw Nadaraya–Watson full-map affinity averaging.
- `static_kridge_full_{g001,g01,g1,g10}`: historical centered full-kernel ridge at $\gamma \in \{0.01, 0.1, 1, 10\} \times \mathrm{Tr}(C_{tt})/N$.
- `spelling` (on `C3` and `Part A`): privileged 1–3 boundary character-gram orthographic control.

---

## 3. Three Pairwise-Disjoint Unseen Confirmation Cohorts + Historical Bridge

All three confirmation cohorts (`C1`, `C2`, `C3`) have **zero `ik14` connectivity overlap** with historical `M3D-01..M3D-19` cohorts (`Part A`, `Part B1`, `Part B2`) and **zero `ik14` overlap with each other**.

### 3.1 Cohort C1 — Experimental Physical Chemistry (`Hydration Free Energy ΔG_hyd`, Cross-Source Transfer)
- **Source panels (sealed in `pauli_inputs.sha256`):**
  - Reference set: `results/molecular_2d_hydration/panel/panel.json` ($n_{\mathrm{ref}} = 338$ FreeSolv compounds, SHA-256 `b42e63cd...`).
  - Held-out external test set: `results/molecular_2d_hydration_external/panel/panel.json` ($n_{\mathrm{test}} = 234$ direct Henry/air–water partition compounds: `44` Sander-only, `89` UFZ-only, `101` overlapping-source, SHA-256 `0de9c35a...`).
- **Design:** Strict single cross-source external transfer (`338` FreeSolv $\to$ `234` External). Avoids the giant 397-molecule connected component that distorts pooled 5-fold CV.
- **Structure weighting & subsets:** The 234 external compounds decompose into connected structure components (largest component `136` molecules) under the historical Bemis–Murcko scaffold + `ECFP4 >= 0.40` rule. **Primary metric is equal structure-component-weighted MAE (kcal/mol)** across external components so the 136-molecule component cannot dominate; **ordinary molecule-weighted MAE**, **Pearson $r$**, **Spearman $\rho$**, and the **74-molecule structurally distant subset** (passing both zero multiring Murcko scaffold overlap and `ECFP4 < 0.40` against all 338 FreeSolv references) are reported as locked secondary analyses.
- **Provenance & scope disclosures:** Three external records (indices `0, 190, 202`) contain Si/Sn outside the LP096 10-element 3D vocabulary but yield valid finite 2D `E7c` descriptors and are retained in this 2D-only study. FreeSolv was previously selected on measured hydration differences and uncertainty, and the external panel restricted to negative, internally consistent measurements (`124/234` share a multiring Murcko scaffold and `95/234` have `ECFP4 >= 0.40` with FreeSolv). This is a cross-source transfer test on selected experimental compilations, not an unbiased sample of unrestricted chemical space.

### 3.2 Cohort C2 — Corrected Untouched ChEMBL Phase-4 Clinical Pharmacology (`n = 228`, `13` ATC-1 Classes)
- **Construction (exact `fullfield_cohort.py` standardized-parent protocol):**
  - Parse all records across `chembl_drugs_p0..p3.json` passing historical `fullfield_cohort.py` organic chemistry filters (RDKit standardized parent, `4–50` heavy atoms with carbon, organic elements `{H,C,N,O,F,P,S,Cl,Br,I}`, neutralizable/valid SMILES).
  - Group all records by standardized parent `ik14`, take the **union of all ATC-1 first-letter prefixes** across all records sharing that parent, retain strictly single-ATC1 parents, and exclude every standardized parent `ik14` appearing in the expanded excluded union (`Part A ∪ Part B1 ∪ Part B2 ∪ C1 ∪ C3`).
  - Select one deterministic representative per parent (identical preference tie-breaker to `fullfield_cohort.py`), apply minimum-10-parents-per-class floor, and assign 5 balanced structure-component folds (`seed = 20261214`, largest-component-first).
- **Locked geometry (outcome-blind pre-verified with Astra):** Exactly **`228` distinct parents** across **`13` ATC-1 classes**, **`172` structure components** (largest `8`), balanced folds `46 / 46 / 46 / 45 / 45`, `>= 5` training references per class in every fold, `0` standardized parent overlap with any prior or sibling cohort, sorted-key digest **`6d97f445f60a5c7443276f7eaf4a77645b29139b129bb0fc695c9604570ae652`**.
- **Provenance & power disclosures:** All source records are ChEMBL `max_phase = 4` historical drugs; `28` representatives carry a withdrawal flag and `25` lack `first_approval` dates (a locked secondary sensitivity excluding withdrawal-flagged representatives yields `178` across `10` classes). Of the `228` parents, `54` share historical multiring scaffolds and `100` have historical `ECFP4 >= 0.40`. Conservative class-weighted effective sample size is `n_eff ≈ 94` structure-equivalent observations, limiting power for small effects.

### 3.3 Cohort C3 — Untouched `molecular_2d_contrasts` `Qwen2.5-7B` + `ZeroNN` Language Retrieval (`n = 430`)
- **Construction & exact archive indexing:**
  - From `results/molecular_2d_contrasts/panel/panel.json` (`488` rows), exclude the `58` rows whose `ik14` overlaps `Part B1` (`0` overlap with `Part A`, `Part B2`, `C1`, or corrected `C2`), retaining **`430` M3D-disjoint rows** (`idx` int64 little-endian digest **`2e40f53d99c6e3ffa909a9ce2b6d79dceebdc1626b0b8d74aa6f398ccadc7043`**).
  - Targets: `qwen = states[768 + idx].reshape(430, 21504)` from `qwen.npz` (6 right-aligned subject-token positions after block 7, BF16->float32, native-radius convention) and `zeronn = atlas[idx]` `(430, 1024)` from `features.npz` (post-projection-normalized convention).
- **Stem+structure-grouped 5-fold split:** Connected components formed by combining Bemis–Murcko scaffold + `ECFP4 >= 0.40` edges WITH shared nonempty USAN stem edges (`231` components, largest `30`, **`0` known stems crossing folds**, exact `86 / 86 / 86 / 86 / 86` test folds, `seed = 20261214`, fold int64 digest **`2894c1c3b5cbcc3617e28f7b07241836778ee258d3fc38e0ff6724e6f40e1723`**).
- **Chart width & locked secondary diagnostics:** Primary rigid alignment width locked at **`128`** (with `344` references, max centered rank `343`), plus `256` as a locked historical sensitivity. Locked secondary analyses report `ZeroNN` replication, `spelling`-only retrieval, `spelling`-adjusted Qwen, missing-stem vs. recorded-stem (`222` rows) stratification, and the known-stem+generic-scaffold-disjoint subset.
- **Provenance disclosures:** Four rows (original indices `155, 158, 302, 344`) contain elements outside the LP096 10-element set and index `24` shifts connectivity under historical standardization; all remain valid under raw 2D `E7c`. Although `0` rows appeared in any prior M3D experiment, `250/430` previously participated in the separate `molecular_2d_contrasts` name program; this is a new M3D operator comparison on archived targets.

### 3.4 Historical Bridge — Part A (`1,011` FDA Drugs, `15` Splits)
- Re-runs all locked M3D-20 arms across the exact `15` historical splits (`5` folds $\times$ `3` draws, `N = 768` references) of `Part A` (`geometry01`/`fullfield01`) with an automated **pre-flight parity check** verifying exact match of `sparse_live_2d` against archived `fullfield01` before confirmatory scoring. Part A is strictly `PRELIMINARY / EXPLORATORY` (not counted in the four primary confirmatory Holm gates).

---

## 4. Four Preregistered Confirmatory Primary Decisions (Holm–Bonferroni `m = 4`, `α = 0.05`)

All four primary gates are evaluated **strictly on the unseen confirmation cohorts (`C1`, `C2`, `C3`)** using positive-improvement differences $\Delta > 0$ (for MAE gates `H1` and `H4`, $\Delta = \mathrm{MAE}_{\mathrm{comp}} - \mathrm{MAE}_{\mathrm{primary}} > 0$). Each multi-comparator gate is an **intersection–union test** (IUT): the gate passes if and only if **every** required comparator contrast is strictly positive ($\min_c \Delta_c > 0$) and the gate-level $p$-value $p_{\mathrm{gate}} = \max_c p_c$ passes Holm–Bonferroni across `m = 4` (`α = 0.05`, ordered thresholds `0.0125, 0.01667, 0.025, 0.05`).

| Gate | Cohort & Primary Endpoint | Primary Tested Arm | Required Comparators (All Must Be Beaten) |
|---|---|---|---|
| **H1 — Hydration Geometry** | **C1** External (`n = 234`, FreeSolv `338` ref) equal structure-component-weighted MAE (`kcal/mol`, lower better) | `pauli_charge_g1` (unweighted `10-NN` mean on cosine similarity) | `raw_sim_10nn`, `unscreened_profile` (`10-NN`), `sparse_live_2d` (`10-NN`) |
| **H2 — Pharmacological Geometry** | **C2** (`n = 228`, `13` ATC-1 classes, `172` components) Macro Recall (`%`) | `pauli_charge_g1` (cosine `10-NN`) | `raw_sim_10nn`, `unscreened_profile` (`10-NN`), `sparse_live_2d` (`10-NN`) |
| **H3 — Language Transfer** | **C3** (`n = 430`, `231` stem+structure components, `86`/fold) `Qwen2.5-7B` fractional Top-10 (`%`) | `pauli_charge_g1` (rigid `128`-D orthogonal Procrustes) | `unscreened_profile` (rigid `128`-D), `sparse_live_2d` (rigid `128`-D), and all 4 `static_kridge_full_{g001,g01,g1,g10}` |
| **H4 — Living Pauli-CLR Adaptive Benefit** | **C1** External (`n = 234`, FreeSolv `338` ref) equal structure-component-weighted MAE (`kcal/mol`, lower better) | `pauli_live_clr` (fixed-drive probe linear readout $\bar{y} + (u_q^{\mathrm{probe}})^\top (y_{\mathrm{tr}} - \bar{y})$) | `pauli_frozen`, `pauli_shadow_clr`, `pauli_gain_ctrl`, `pauli_rank0_ctrl`, `pauli_frozrank_ctrl` (all with identical fixed-drive linear readout & training-mean intercept) |

### 4.1 Resampling & Statistical Qualifications

- **Paired group inference:** Every contrast computes a 95% group-bootstrap confidence interval (`4,000` resamples over intact structure components, preserving `C1` equal component weights and `C2`/`C3` group blocks) and a one-sided paired component sign-flip $p$-value (`10,000` random sign flips, exact `(1 + count) / (1 + 10000)` floor `9.999e-5`), using fixed deterministic RNG streams keyed to cohort + contrast name.
- **Inference qualification (explicit):** On **C1** (`H1`, `H4`), the 338-molecule FreeSolv reference bath is completely fixed and disjoint from the 234 external queries, removing cross-fitting dependence; exact finite-sample sign-flip validity still requires conditional sign-symmetry (exchangeability) of paired component-level error differences under the null, and without that symmetry assumption `H1`/`H4` intervals and $p$-values are **approximate conditional inference** on the fixed reference bath. On **C2** (`H2`) and **C3** (`H3`), 5-fold cross-fitting induces overlapping training folds and shared test galleries; group sign-flip and bootstrap intervals are explicitly labeled **approximate conditional cross-fit inference**. All sign-flip comparisons use a shared scale-aware tie tolerance $\max(10^{-12}, 10^{-12}\sum_g |d_g|)$ to prevent floating-point rounding drift from discarding mathematically tied permutations.

### 4.2 Hard Kill Conditions & Honesty Rules

1. **Failed formal/numerical gates invalidate affected claims:** Any Lean proof failure (`sorry` or non-allowlisted axiom), failed Living Pauli-CLR positivity/ascent certification, target rank insufficiency (`< 128` on C3), cohort digest mismatch, or train/test group leak invalidates the affected evaluation; failed receipts are preserved untouched.
2. **H4 falsification boundary:** If `H4` fails to pass Holm-4 (even with perfect monotone free-capital ascent $\Delta F^*_{\mathrm{PS}} > 0$ and substantial bond motion), we report an **HONEST NULL** closing the autonomous static-bath adaptive-benefit claim under this Pauli-CLR regime.
3. **Locked secondary dense-vs-sparse screening contrast:** Across `C1`, `C2`, `C3`, and `Part A`, we report `pauli_charge_g1 − pauli_sparse_g1` as a locked secondary mechanistic test of whether dense full-field coupling beats sparse top-25 coupling once Pauli screening is active.
4. **Zero post-hoc threshold/arm swapping:** Neither $\gamma_0$, $r$, width `128`, cohort filters, nor primary gate definitions may be changed after inspecting any C1, C2, or C3 predictive outcome.
