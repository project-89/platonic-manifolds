# M3D-21 Preregistration Protocol — Onsager Cavity Driven Living Pauli-Screened Lattice (`cavity01`)

**Study ID:** `M3D-21` (`cavity01`)  
**Evidence Tier:** `HYPOTHESIS` (prospectively locked protocol prior to opening or scoring any predictive outcome on `D1`, `D2`, or `D3`)  
**Stage-1 Co-Design:** Incorporates every mathematical, causal-control, cohort-integrity, and statistical correction from Astra Stage-1 Co-Design (read-only, outcome-blind).  
**Scope & Philosophy:** Pure coupled-oscillator physics, mathematics, and geometry — zero neural networks, zero backpropagation, zero hyperparameter grid search for the living lattice, with explicit acknowledgment of the exact mathematical correspondence between the Onsager cavity reaction-field objective and reference-only Leave-One-Out (LOO / Allen PRESS) multi-kernel ridge model selection.

---

## 1. Scientific Motivation & Exact Mathematical Law

In `M3D-20` (`pauli01`, commit `bfa8e7176e3fe60a5c2bb07d26c02d3fbb3b6e92`), static zero-knob Pauli screening ($G^*(K) = K_+(K_+ + \gamma I)^{-1}$) reversed the unscreened dense-network collapse across every domain and outperformed all six comparators on `C3` Qwen2.5-7B (`+5.35` to `+15.35 pp`, `p_raw = 0.0207`, `p_holm4 = 0.0828`, `0/4` Holm-4). By contrast, autonomous static-bath Living Pauli-CLR (`H4`) closed as a clear honest null (`0/5` beats) because self-feedback inside an unchanging, unforced library preserved `0.99999` rank correlation with its frozen initial drive.

**Central hypothesis of M3D-21:** When a living, resource-conserving Pauli-Screened chemical lattice (`dK/dt ≠ 0`) is driven by a **live external physical or linguistic field** $Y_{\mathrm{tr}}$ (strictly reference-only; zero test labels) via its **self-interaction-subtracted Onsager cavity field**, it reorganizes its multi-scale chemical-channel composition specifically to each environment, survives causal controls that isolate chemical reorganization from ordinary regularization tuning (`cav_gamma_only`, `cav_gamma_matched`, `kridge_loocv`), and seamlessly re-adapts when the external environment switches mid-trajectory (`dg → mp` and `mp → dg`).

### 1.1 Ten Pure-Physics PSD Chemical Channels + Living Thermal Floor

Every split constructs `10` symmetric positive-semidefinite, unit-diagonal chemical channels $B_1, \dots, B_{10} \succeq 0$ plus an explicit thermal screening floor $B_0 = I$ (strictly reference-only mean and population standard deviation for every descriptor RBF channel; no winsorization, no outcome-dependent filtering):

- **Structural & pharmacophore Tanimoto channels (`5`):**
  1. `ECFP2` (Morgan radius `1`, `2048` bits)
  2. `ECFP4` (Morgan radius `2`, `2048` bits)
  3. `ECFP6` (Morgan radius `3`, `2048` bits)
  4. `FCFP4` (feature-based Morgan radius `2`, `2048` bits)
  5. `MACCS` (`167`-bit structural keys)
- **Physicochemical descriptor RBF channels (`5`, $K_{ij} = \exp(-\|z_i - z_j\|_2^2 / (2 d_g))$, unit diagonal):**
  6. `Elec_TPSA`: `[TPSA, MolMR, CalcLabuteASA]` ($d_g = 3$)
  7. `HBond`: `[CalcNumHBD, CalcNumHBA, CalcNumHeteroatoms]` ($d_g = 3$)
  8. `LogP_Fsp3`: `[MolLogP, FractionCSP3]` ($d_g = 2$)
  9. `Size_Arom`: `[MolWt, HeavyAtoms, CalcNumRings, CalcNumAromaticRings]` ($d_g = 4$)
  10. `Topo_Flex`: `[CalcNumRotatableBonds, BertzCT, BalabanJ]` ($d_g = 3$)
- **Total bath operator & exact causal decomposition:**
  $$K(x) = \sum_{\ell=1}^{10} a_\ell x_\ell B_\ell, \qquad M(x) = x_0 I + K(x), \qquad a_0 = 1,\quad a_{1..10} = \frac{1}{10},\quad x_\ell(0) = 1.$$
  Under conserved total budget $\sum_{\ell=0}^{10} a_\ell x_\ell = 2$, defining chemical mass $s = 2 - x_0$, normalized chemical composition $p_\ell = a_\ell x_\ell / s$ ($\sum_{\ell>0} p_\ell = 1$), and effective regularization $\lambda = x_0 / (2 - x_0)$, we have
  $$M(x) = s\!\left(\sum_{\ell=1}^{10} p_\ell B_\ell + \lambda I\right),$$
  cleanly separating the **1 regularization degree of freedom** ($\lambda$) from the **9 relative chemical-channel allocation degrees of freedom** ($p_1, \dots, p_{10}$).

### 1.2 Exact Projected-Precision Onsager Cavity Free Capital

For any centered, globally unit-mean-square normalized reference field $\widetilde{Y} = H Y / s_Y$ ($H = I - \frac{1}{N}\mathbf{1}\mathbf{1}^\top$, $s_Y^2 = \frac{1}{N}\|H Y\|_F^2 > 0$, strictly $O(D)$-invariant and preserving the natural variance spectrum), let $Q = M(x)^{-1}$ and define the **projected precision operator** eliminating the unpenalized intercept:
$$P \;=\; Q - \frac{Q \mathbf{1}\mathbf{1}^\top Q}{\mathbf{1}^\top Q \mathbf{1}} \;=\; H(H K H + x_0 I)^{-1} H, \qquad P\mathbf{1} = 0,\quad d_i = P_{ii} > 0 \;\;(N \ge 2).$$
Setting $U = P \widetilde{Y}$, the exact deleted-row residual with the unpenalized intercept refitted on the remaining $N - 1$ references is $Y_i - \widehat{Y}_{-i}(i) = (P Y)_i / P_{ii}$, and the **Onsager Cavity Free Capital** is
$$\mathcal{E}_{\mathrm{cav}}(x; Y) \;=\; -\frac{1}{2N}\sum_{i=1}^N \frac{\|U_i\|_2^2}{d_i^2} \;=\; -\frac{1}{2N}\sum_{i=1}^N \frac{(P G_Y P)_{ii}}{P_{ii}^2}, \qquad G_Y = \widetilde{Y}\widetilde{Y}^\top.$$
Using the exact matrix derivative $\delta P = -P(\delta M)P$, the exact local channel cavity drive is
$$c_\ell(x) \;=\; \frac{1}{a_\ell}\frac{\partial \mathcal{E}_{\mathrm{cav}}}{\partial x_\ell} \;=\; \frac{1}{N}\mathrm{Tr}\!\Big[\big(P D P G_Y P - P W P\big)\,B_\ell\Big], \qquad D = \mathrm{diag}(d_i^{-2}),\quad W = \mathrm{diag}(\|U_i\|_2^2 / d_i^3).$$

**Exact external readout (matching the cavity law identically):**
- **Regression / state prediction:** $\widehat{Y}_q = b + k_q P Y$, where $b = (\mathbf{1}^\top Q Y)/(\mathbf{1}^\top Q \mathbf{1})$ and $k_q = \sum_{\ell=1}^{10} a_\ell x_\ell B_{\ell,qt}$ uses the **evolved channel mixture**.
- **Screened charge coordinates (for rigid alignment on `D3`):** $U_{\mathrm{ref}} = K_{tt} P$, $U_q = K_{qt} P$ (exact duplicate-query invariance, exact scale invariance under $M \mapsto cM$, centered rank up to $N - 1$).

**Explicit mathematical qualifications:**
1. $-\mathcal{E}_{\mathrm{cav}}(x; Y)$ is identically half the normalized reference conditional PRESS (exact LOO MSE with reference-fitted feature scales held fixed) of unpenalized-intercept multi-kernel ridge regression.
2. $\mathcal{E}_{\mathrm{cav}}(x)$ is **genuinely non-concave** (explicit $3 \times 3$ analytic counterexample proven in `DrivenPauliLattice.lean`); monotone ascent guarantees local improvement along a trajectory, not global optimality or initialization independence.
3. On `D3`, $\mathcal{E}_{\mathrm{cav}}$ is a continuous-field surrogate for Top-10 retrieval; there is no theorem equating cavity ascent to improved Top-10 retrieval.

### 1.3 Zero-Knob Conserved-Resource Living Onsager Cavity CLR (`dK/dt ≠ 0`)

$$\dot{x}_\ell \;=\; \eta\, R_0(x_\ell)\Big(c_\ell(x) - \mu(x)\Big), \qquad \mu(x) \;=\; \frac{\sum_{m=0}^{10} a_m R_0(x_m)\,c_m(x)}{\sum_{m=0}^{10} a_m R_0(x_m)}, \qquad R_0(x) = \frac{I_1(x)}{I_0(x)}.$$

- **Exact budget conservation:** $\frac{d}{dt}\sum_{\ell=0}^{10} a_\ell x_\ell \equiv 0$.
- **Exact monotone ascent:** $\dot{\mathcal{E}}_{\mathrm{cav}} = \eta \sum_{\ell=0}^{10} a_\ell R_0(x_\ell)(c_\ell(x) - \mu(x))^2 \ge 0$.
- **Exact scale & orthogonal symmetries:** $\mathcal{E}_{\mathrm{cav}}(c M; Y O) = \mathcal{E}_{\mathrm{cav}}(M; Y)$ ($\forall c > 0$, $O \in O(D)$) and weighted Euler law $\sum_{\ell=0}^{10} a_\ell x_\ell c_\ell(x) = 0$.
- **Exact restricted `cav_gamma_only` flow:** Holding composition fixed at $p^0$ ($x_0 = u$, $x_\ell = (2 - u) p_\ell^0 / a_\ell$), projecting the identical CLR mobility gives
  $$\dot{u} \;=\; \eta\,\frac{c_0 - \sum_{\ell>0} p_\ell^0 c_\ell}{1/R_0(u) + \sum_{\ell>0} (p_\ell^0)^2 / [a_\ell R_0(x_\ell)]}.$$
  For uniform $p_\ell^0 = 1/10$, this simplifies to $\dot{u} = \eta \frac{R_0(u) R_0(2-u)}{R_0(u)+R_0(2-u)}(c_0 - \frac{1}{10}\sum_{\ell=1}^{10} c_\ell)$.

### 1.4 Locked Numerical Integration & Certification Certificate

- **Arithmetic:** Float64 symmetric Cholesky solves; initial amplitudes $x_\ell(0) = 1$, budget `2.0`.
- **Physical horizon & steps:** $\eta = 1.0$, $T = 256.0$ per environmental segment (`STEPS = 256` nominal explicit midpoint steps, `REFINE_STEPS = 512` run on **every primary trajectory**; switching checkpoints at $t \in \{0, 64, 128, 192, 256\}$). (Chosen from spent historical `C1` relaxation profiling so `cav_live` traverses `> 80%` of its free-capital climb while `cav_shadow` remains strictly inside the certified interior.)
- **Certification thresholds (failure invalidates affected trajectory; zero silent clamping or renormalization):**
  - Deterministic step bisection up to `MAX_BISECT = 12` levels whenever any midpoint/endpoint amplitude $\le 10^{-10}$, accepted-step ascent fails ($E_{t+1} < E_t - 10^{-12}$, or $L_{\mathrm{shadow}}(x_{t+1}) < L_{\mathrm{shadow}}(x_t) - 10^{-12}$ for shadow), or budget residual $|\sum a_\ell x_\ell - 2| > 10^{-11}$.
  - Positive cavity diagonals $P_{ii} > 0$ and spectral condition number $\kappa_2(M) < 10^{12}$ at every accepted step.
  - Refinement agreement on every primary trajectory: $\|x_{512} - x_{256}\|_\infty \le 10^{-4}$ and $|E_{512} - E_{256}| \le 10^{-7}$.
- **Formal Lean 4 companion (`lean/DrivenPauliLattice.lean`, `0 sorry`, axioms `[propext, Classical.choice, Quot.sound]`):**
  1. `cavity_precision_projected`
  2. `cavity_press_identity`
  3. `cavity_precision_derivative`
  4. `cavity_capital_gradient`
  5. `cavity_scale_euler`
  6. `cavity_clr_conserved_ascent`
  7. `cavity_clr_positive` (first-zero exclusion under explicit bounded-drive premises + SPD preservation)
  8. `cavity_gamma_restriction`
  Plus supporting lemmas for $O(D)$ invariance and the $3 \times 3$ non-concavity counterexample.

---

## 2. Complete Causal Control Battery

Every primary arm and control is locked before execution:
1. `cav_live`: full 11-channel resource-conserved Onsager Cavity CLR ($x_0, x_1, \dots, x_{10}$).
2. `frozen_unif`: static uniform 10-channel kernel, $\lambda = 1$ ($x_\ell \equiv 1$).
3. `pauli_e7c_frozen`: exact historical M3D-20 `E7c` operator at equipartition $\gamma = 1$.
4. `cav_gamma_only`: exact 1D restricted CLR flow adjusting regularization $u = x_0$ only (uniform $p = 1/10$, or inherited $p^A$ during switching).
5. `cav_gamma_matched`: uniform composition $p = 1/10$ at `cav_live`'s exact terminal $\lambda_T = x_{0,T}/(2 - x_{0,T})$.
6. `cav_mix_only` (locked secondary): fix $x_0 = 1$ and redistribute chemical mass among $x_1, \dots, x_{10}$ only.
7. `cav_shadow`: freeze initial drive $c(x_{\mathrm{start}}; Y)$ while recomputing live chemical potential $\mu(x)$; certified against its own linear potential $L_{\mathrm{shadow}}(x) = \sum_\ell a_\ell x_\ell c_\ell^{\mathrm{start}}$ with identical interior/conditioning checks.
8. `cav_sham`: `16` fixed deterministic reference-row permutations before evolution, restoring true reference targets for the final readout; compared against the **mean held-out loss** across the `16` independent trajectories (never ensembled predictions). During switching, permute the new B field only.
9. `kta_static`: reference-only centered KTA $h_\ell = \max(0, \langle H B_\ell H, H G_Y H\rangle_F / (\|H B_\ell H\|_F \|H G_Y H\|_F))$, $p_\ell = h_\ell / \sum_j h_j$ (uniform fallback if all zero), paired with its own deterministic reference-only LOO-CV regularization $\lambda^* \in [10^{-6}, 10^6]$.
10. `kridge_loocv` & `e7c_kridge_loocv`: deterministic global 1D minimization of exact normalized projected PRESS over $\log_{10}\lambda \in [-6, 6]$ (dense 241-point log grid + Brent refinement in every local bracket, including endpoints and historical grid `{0.01, 0.1, 1, 10}`, deterministic tie-break toward $\lambda = 1$). On `D3`, evaluated BOTH as `kridge_loocv_charge` (under rigid Procrustes) and `kridge_loocv_direct` (direct target-chart prediction).
11. `static_kridge_full_{g001,g01,g1,g10}`, `unscreened_profile`, `sparse_live_2d`, `sparse_fixed_2d`, `spelling`: exact M3D-20 historical comparators on `D3`.
12. `wrong_env_frozen` & `cold_B`: during `D1` environmental switching (`dg → mp` and `mp → dg`), clone the complete A endpoint into `switch_live`, `wrong_env_frozen`, `switch_gamma_only`, `switch_shadow`, and `switch_sham`, switch only the external field to B, verify identical B predictions at $t = 0$, evaluate at $t \in \{0, 64, 128, 192, 256\}$, and compare against `cold_B` (started fresh from uniform $x = \mathbf{1}$). Also run locked secondary `A → B → A` reversibility.

---

## 3. Three Pairwise-Disjoint Untouched Confirmation Cohorts (`0` Overlap with `M3D-01..M3D-20`)

All three cohorts have **zero `ik14` overlap** with the expanded `3,751`-key `M3D-01..M3D-20` exclusion universe (`4aa90bec...`) and **zero pairwise overlap** with each other. All union-find groupings use minimum-member roots ranked in ascending root order, and all 5-fold secondary splits use `seed = 20261214`.

### 3.1 Cohort D1 — `molecular_2d_hydration_balance` (`n = 334`, Dual Physical Environments: Hydration `dg` & Melting Point `mp`)
- **Geometry:** `334` molecules (all finite 15 descriptors & nonempty fingerprints; 1 Si-containing row `127`; ZERO drug names), `139` structural components (`max = 88`), exact sorted-key digest `9f4e1a3f771b18677a44aa2f27340ba911623d5813f35b7712035425f72d2096`, bound split digest `d4b3d6e2b7227479ecade8794cbe4ef62a1de632404fce2396eb928327dd0ba8`.
- **Primary fixed-reference transfer:** Two largest structural components as fixed reference (`110` molecules) → `224` held-out molecules across `137` intact components (`0` cross-split multiring scaffolds, `0` cross-split `ECFP4 >= 0.40`).
- **Locked secondary sensitivities:** Grouped 5-fold CV (`88/62/62/61/61`, digest `f9a9ca2f...`) AND **direct-plus-reserved hydration sensitivity** (`116` molecules: `71` direct Sander M/UFZ 1 + `45` reserved FreeSolv, `72` components, `24/23/23/23/23` folds; excluding the `218` indirect Sander V/UFZ 2 records whose hydration estimates can be physically coupled to melting through vapor pressure/solubility). Separate direct / reserved / indirect error breakdowns reported.

### 3.2 Cohort D2 — `molecular_2d_properties` (`n = 288`, Zero-Name Solid/Liquid Phase & Appearance Descriptions)
- **Geometry:** All `288` retained (all 15 descriptors finite; 15 rows outside 10-element organic set, 7 non-carbon). Join standardized-parent duplicate pair `(131, 227)` AND `4` outcome-blind sorted-word-bag duplicate description pairs `(9,161), (31,163), (47,134), (101,112)` → `166` corrected components (`max = 58`), sorted-key digest `920647c3a7e3751ea82f9bf869dbe67cf027b12a49d84b6a6402840f538d0066`, bound split digest `35e820b031316d706e7d5878a872284aaa8acf53078139b9ab3668c903e32e62`.
- **Primary fixed-reference transfer:** Two largest corrected components as fixed reference (`91` molecules: `53` solid, `38` liquid) → `197` held-out molecules (`91` solid, `106` liquid) across `164` intact components (`0` cross-split multiring scaffolds, `0` cross-split `ECFP4 >= 0.40`).
- **Provenance & secondary analyses:** State labels are PubChem text-derived annotations (not uniform-temperature controlled measurements); Qwen/ZeroNN appearance vectors are evaluated strictly as separate locked secondary language-field experiments (never as predictors of the state label). Also report 5-fold CV (`dd68b35a...`), Macro Recall / Balanced Accuracy, and the `272`-molecule carbon-containing historical-element sensitivity.

### 3.3 Cohort D3 — `molecular_2d_differences` (`n = 1,035` Retained, `499 → 536` Stem+Structure-Disjoint Language Transfer)
- **Exclusions & indexing:** Exclude original zero-based indices `285` (`YXRDKMPIGHSVRX`) and `759` (`PTOAARAWEBMLNO`) overlapping M3D-20 `C2` (`0` overlap with `D1`, `D2`, or any other prior M3D cohort), retaining `1,035` rows (`idx` digest `6733bd041d277e546ff10d2b21c8574a55915d9f2834d4f99b3cb3b3fbd6113c`, sorted-key digest `863947f81a0f2f4b091efba49ed6f6e0bb7313646a89e50890242f6ead710e67`). Targets: `qwen = states[768 + idx].reshape(1035, 21504)` (native-radius convention) and `zeronn = atlas[idx]` `(1035, 1024)` (post-projection-normalized convention).
- **Corrected semicolon-split stem+structure partition:** Join rows sharing any semicolon-separated stem token (`token.strip().casefold()`) alongside historical structural edges → `92` components (`0` individual stem crossings, `0` multiring scaffolds crossing, `0` `ECFP4 >= 0.40` crossing, max cross-split `ECFP4 = 0.396825`), bound split digest `65e762028b0cc1b3a91d3234ab7e976796af659e3ccf08179bac5b93f9bd697d`.
- **Primary fixed-reference transfer:** Largest component (`499` reference drugs, `57` stems) → fixed `536`-drug held-out gallery (`91` intact components, `109` stems), primary rigid alignment width **`256`** (`128`-D sensitivity, `465`-row generic-scaffold-disjoint sensitivity, `ZeroNN` replication, `spelling`-only, and `spelling`-adjusted Qwen reported as locked secondaries). Two retained molecules contain boron; ChEMBL-37 triple/pair curation and name-length selection are disclosed up front.

---

## 4. Five Preregistered Confirmatory Decisions (Holm–Bonferroni `m = 5`, `α = 0.05`, IUT)

Define the core adaptive comparator set $\mathcal{C} = \{\text{frozen\_unif},\ \text{cav\_gamma\_only},\ \text{cav\_gamma\_matched},\ \text{cav\_shadow},\ \text{cav\_sham},\ \text{kta\_static},\ \text{kridge\_loocv}\}$. All differences are oriented so $\Delta > 0$ favors the tested primary arm. Every multi-comparator/multi-field gate is an intersection–union test ($p_{\mathrm{gate}} = \max_{c,e} p_{c,e}$, $\Delta_{\min} = \min_{c,e} \Delta_{c,e} > 0$), evaluated via **`99,999` deterministic paired component sign flips** (floor `1e-5`, scale-aware tie tolerance $\max(10^{-12}, 10^{-12}\sum_g |d_g|)$) and **`10,000` intact-component bootstrap resamples**, adjusted by Holm–Bonferroni across `m = 5` (`0.01000, 0.01250, 0.01667, 0.02500, 0.05000`).

| Gate | Cohort & Primary Endpoint | Tested Primary Arm | Required Comparators (All Must Be Beaten) |
|---|---|---|---|
| **H1 — Dual-Environment Physical Adaptation** | **D1** (`110 → 224`, `137` comp): separate equal-component MAEs on BOTH `dg` (`kcal/mol`) AND `mp` (`°C`) | `cav_live` (projected cavity readout) | Every member of $\mathcal{C}$ (`7` comparators) on **BOTH** `dg` AND `mp` (`14` contrasts) |
| **H2 — Non-Stationary Environmental Switching** | **D1** (`110 → 224`, `137` comp): equal-component trapezoidal time-integrated MAE over $t \in [0, 256]$ in BOTH `dg → mp` AND `mp → dg` | `switch_live` (re-adapting from $x^A(T)$) | `wrong_env_frozen`, inherited `switch_gamma_only`, `switch_shadow`, `switch_sham` in **BOTH** directions (`8` contrasts) |
| **H3 — Appearance-State Adaptation** | **D2** (`91 → 197`, `164` comp): equal-component Brier loss on solid (`1`) / liquid (`0`) (predictions clipped to `[0, 1]` for Brier only) | `cav_live` (using state field exclusively) | Every member of $\mathcal{C}$ (`7` comparators) |
| **H4 — Static Pauli-Screening Replication** | **D3** (`499 → 536`, `91` comp): molecule-weighted Qwen2.5-7B fractional Top-10 (`%`), rigid `256`-D | Historical `E7c` `pauli_charge_g1` | `unscreened_profile`, `sparse_live_2d`, and all 4 `static_kridge_full_{g001,g01,g1,g10}` (`6` contrasts) |
| **H5 — Driven Language Adaptation** | **D3** (`499 → 536`, `91` comp): molecule-weighted Qwen2.5-7B fractional Top-10 (`%`), rigid `256`-D | `cav_live` (projected charge `K_T P_T`, rigid `256`-D) | `pauli_e7c_frozen`, `frozen_unif`, `cav_gamma_only`, `cav_gamma_matched`, `cav_shadow`, `cav_sham`, `kridge_loocv_charge`, `kridge_loocv_direct` (`8` contrasts) |

### 4.1 Inference Qualifications & Hard Kill Conditions

- **Inference qualifications:** Fixed disjoint reference baths eliminate cross-fitting overlap; exact finite-sample sign-flip validity still requires conditional component sign symmetry (without which inference is approximate conditional inference). On `D3`, a shared `536`-drug gallery creates dependence across queries and size-weighted effective component count is `n_eff ≈ 29.6` (equal-component Top-10 is reported alongside molecule-weighted Top-10). All 5-fold CV sensitivities carry the approximate cross-fit qualification.
- **Hard kill conditions:** Any manifest/exclusion/digest mismatch, cross-split identity/stem/scaffold/ECFP4 leak, held-out target leakage into reference fitting, failed PRESS/finite-difference parity, failed budget/SPD/conditioning/positivity/ascent/refinement certificate, insufficient chart rank, failed required comparator, or Lean `sorry`/unauthorized axiom invalidates the affected evaluation. Valid execution failing a Holm-5 gate is recorded transparently as an **HONEST NULL** preserving Astra's full diagnostic attribution matrix (`gamma_only` vs `shadow` vs `sham` vs `kridge_loocv` vs `cold_B` vs `direct+reserved` sensitivity).
