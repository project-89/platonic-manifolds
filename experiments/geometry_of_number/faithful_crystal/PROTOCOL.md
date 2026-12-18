# Experiment R-X10 Pre-Registered Protocol
## Faithful Crystals: Boltzmann Self-Distinguishability, Composite Shadow-Collapse Immunity, Online Immune Cauterization, and Emergent 3D Symmetry

- **Evidence tier (pre-run):** `HYPOTHESIS` (empirical confirmatory suite will publish at `PRELIMINARY / EXPLORATORY`; formal packet [FaithfulCrystal.lean](../faithful_crystal_proof/FaithfulCrystal.lean) is `PROVEN (Lean 4)`, 33 declarations, `0 sorry`, standard axioms only, Foundation pin `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`).
- **Core physical philosophy:** Zero neural networks, zero backpropagation, zero supplied coordinates, and zero symbol/group labels. All primary systems are genuinely **living 3-sector coupled-oscillator gauge lattices** ($\dot Q \neq 0, \dot R \neq 0, \dot K \neq 0$) ascending a single unified $O(D)$-invariant Free Coherence Capital functional.

---

## 1. Scientific Motivation & Exact Unified Living Dynamics

Experiment R-X9 (`arith_clash`) established that non-commuting addition and multiplication force curved non-Abelian gauge geometry and dynamic lie-pruning under Foundation's unshifted `CLR` law, while uncovering two sharp mechanistic failure modes:
1. **Shadow-collapse traps:** Quartic Nematic repulsion $-\frac{\gamma_2}{4N}\|Q^\top Q\|_F^2$ cannot distinguish a colliding pair ($\langle q_i, q_j\rangle = +1$) from an antipodal pair ($\langle q_i, q_j\rangle = -1$), allowing composite rings (`Z_15`) and non-Abelian symmetry groups to collapse distinct symbols onto lower-dimensional quotient shadows (`true_obs_align ≈ 1.0`, `max_{i != j} <q_i, q_j> → 1.0`).
2. **Site-collision reversals and online perturbations:** Corrupted prime fields occasionally collapsed pairs of sites under Nematic-only repulsion, and exploratory diagnostics revealed that settled curved crystals exhibit elastic snap-back to violent curvature kicks and living immune cauterization of newly betrayed bonds.

R-X10 augments R-X9's 3-sector Free Coherence Capital with **InfoNCE Boltzmann Self-Distinguishability** (matching `FaithfulCrystal.lean` up to the Nematic parameter specialization $\gamma_{2,\mathrm{Lean}} = \gamma_{2,\mathrm{Python}}/N$ and an additive per-edge constant offset from integrating maintenance from $0$ in Python versus Foundation's reference base $1$, which leaves all derivatives, continuous trajectories, and within-world restart rankings unchanged):

$$
F_{\text{InfoNCE}}(Q, R, K) =
\sum_{a=1}^{M_{\text{op}}} \sum_{e=(u,v)} \Big[K_{a,e}\langle q_v, R_a q_u\rangle - U_r(K_{a,e})\Big]
- \frac{\gamma_1}{2}\Big\|\sum_{i=1}^N q_i\Big\|^2
- \frac{\gamma_2}{4N}\|Q^\top Q\|_F^2
- \frac{\gamma_d}{\beta}\sum_{i=1}^N \log\!\left(\frac{1}{N}\sum_{j=1}^N e^{\beta\langle q_i, q_j\rangle}\right),
$$

with coupled unit-sphere site flow $\dot q_i = \mathrm{Proj}_{T_{q_i} S^{D-1}}(\nabla_{q_i} F_{\text{InfoNCE}})$, skew-symmetric Lie-algebra gauge flow $\dot R_a = \eta_R \Omega_a R_a$ integrated by exact Cayley retraction on $SO(D)$, and Foundation's unshifted `CLR` plasticity $\dot K_{a,e} = \eta_K [R_0(K_{a,e}) c_{a,e} - 2 K_{a,e} / r]$ (with numerical lower floor `k_floor = 1e-9`; the exact continuous Lean ascent theorem applies to the unmodified positive-bond flow, while discrete RK2 stepping and `k_floor` are verified empirically in Gate 1).

**Analytical inverse temperature $\beta = 8.0$ (conditional InfoNCE penalty scope):** `infonce_total_crystal_beats_shadow` in `FaithfulCrystal.lean` certifies strictly that the **InfoNCE self-distinguishability penalty alone** (`infoncePotential`) is strictly lower on any $c_{\max}$-separated faithful crystal than on any exact quotient shadow in which *every* site belongs to a collision cluster of size $\ge m \ge 2$ whenever $\beta > \frac{\log((N-1)/(m-1))}{1 - c_{\max}}$. At $c_{\max} = 0.50$, the worst-case $m = 2$ bounds are $4.80$ ($A_4, N=12$), $5.28$ ($\mathbb{Z}_{15}, N=15$), $5.99$ ($\mathbb{Z}_{21}, N=21$), and $6.27$ ($S_4, N=24$) — and for the natural composite quotient clusters $m = 3$ they are $3.89$ ($\mathbb{Z}_{15} \to \mathbb{Z}_5$) and $4.61$ ($\mathbb{Z}_{21} \to \mathbb{Z}_7$) — all strictly below our locked $\beta = 8.0$. Because total Free Coherence Capital also includes edge, maintenance, centering, and Nematic terms and because empirical collapses can involve a single colliding pair rather than a uniform cluster partition, total-capital dominance remains an open hypothesis (not directly established by Gates 2 and 5, whose confirmatory endpoints test empirical accuracy, site separation, shadow-collapse avoidance, and relation fidelity).

---

## 2. Locked Parameters, Disjoint Production Splits & Symmetric Dev Selection

All production splits use strictly disjoint seeds **`PRODUCTION_SEEDS = 300001..300184`** (guarded against accidental reuse in tests), fresh independent anonymous symbol permutations, and zero answer leakage:

| Split | Worlds | Seeds | World Family & Corruption | Gauge & Locked Physics Parameters |
|---|---:|---|---|---|
| `dev` | 24 | `300001..300024` | 8 $\mathbb{F}_{13}(g=3)$ + 8 $\mathbb{F}_{19}(g=7)$ + 8 $A_4$ (all `frac_lie = 0.25`) | Strictly selects rival grids (`huber_flow_infonce`, `tukey_flow_infonce`, `ungated_clr_infonce`, `huber_irls_procrustes`, `tukey_irls_procrustes`) |
| `eval_a` | 56 | `300025..300080` | 20 $\mathbb{Z}_{15}(g=2)$ (`SO(6)`), 20 $\mathbb{Z}_{21}(g=2)$ (`SO(9)`), 16 Prime $\mathbb{F}_{17}(g=2)$ (`SO(6), SO(9)`), clean (`frac_obs=0.87, frac_lie=0`) | `beta=8.0, gamma1=0.2, gamma2=2.5, gamma_d=2.0, r_clr=6.0, eta_R=1.2, eta_K=0.25, dt=0.04, steps=2500, n_restarts=5` |
| `eval_b_corrupt` | 32 | `300081..300112` | 16 $\mathbb{F}_{13}(g=3)$ (`frac_obs=0.85`: 11 true + 3 lies = 14 obs) + 16 $\mathbb{F}_{19}(g=7)$ (`frac_obs=0.84`: 16 true + 4 lies = 20 obs), `frac_lie=0.25` | `SO(6)`, `beta=8.0, gamma1=0.2, gamma2=1.5, gamma_d=1.5, r_clr=4.6, eta_R=1.2, eta_K=0.25, dt=0.04, steps=2500, n_restarts=5` |
| `eval_b_shock` | 32 | `300113..300144` | 16 clean $\mathbb{F}_{13}(g=3)$ (`frac_obs=0.85`: 11 true) + 16 clean $\mathbb{F}_{19}(g=7)$ (`frac_obs=0.84`: 16 true), `frac_lie=0` → Phase 2 matched forks: (a) curvature kick `eps=2.0` (`1200` steps), (b) uniform random betrayal of 1 clean observed edge/op (`2` edges/world, `2000` steps; pre-shock $K$ of betrayed bonds logged in Gate 4) | Same locked Phase-1 parameters as `eval_b_corrupt`; Phase 2 forks share bit-identical settled `(Q, R, K, F)` |
| `eval_c` | 40 | `300145..300184` | Non-arithmetic 3D symmetry groups: 20 $A_4$ (12 tetrahedron orientations, `SO(3)`, `frac_obs=0.84`: 10 true + 2 lies = 12 obs) + 20 $S_4$ (24 cube orientations, `SO(6)`, `frac_obs=0.80`: 19 true + 5 lies = 24 obs), `frac_lie=0.25` (`n_lie = round(0.25 * n_true)`) | `beta=8.0, gamma1=0.2, gamma2=1.5, gamma_d=2.0, r_clr=4.6, eta_R=1.2, eta_K=0.25, dt=0.04, steps=2500, n_restarts=5`, causal fork at step `1250` |

**Rival dev hyperparameter grids (selected strictly on `dev` by mean held-out accuracy across `dev_f13 + dev_f19 + dev_a4`, with ties broken by lowest index):**
- `huber_flow_infonce`: `m_delta ∈ [0.20, 0.25, 0.35, 0.50]` (identical InfoNCE + Nematic + centering regularizers as `live_infonce`).
- `tukey_flow_infonce`: `m_delta ∈ [1.00, 1.30, 1.60, 2.00]` (identical InfoNCE + Nematic + centering regularizers).
- `ungated_clr_infonce`: `ungated_c_drive ∈ [0.75, 0.85, 0.90, 0.95]` (identical InfoNCE + Nematic + centering + CLR mobility/maintenance, alignment replaced by constant drive).
- `huber_irls_procrustes`: `delta ∈ [0.30, 0.50, 0.80]` — consistent monotone regularized alternating IRLS Orthogonal Procrustes maximizing one single explicit objective $J_{\mathrm{IRLS}}(Q, R) = -\sum_{a,e}\rho_\delta(\|q_v - R_a q_u\|_2) - \frac{\gamma_1}{2}\|\sum_i q_i\|_2^2 - \frac{\gamma_2}{4N}\|Q^\top Q\|_F^2$ via exact MM weighted $SO(D)$ Procrustes updates, damped Riemannian tangent gradient ascent on $S^{D-1}$ with monotone backtracking acceptance, best-iterate custody, and final Procrustes + IRLS weight refit.
- `tukey_irls_procrustes`: `delta ∈ [0.80, 1.10, 1.50]` — same consistent monotone regularized alternating IRLS Orthogonal Procrustes engine with Tukey biweight $\rho_\delta$.

---

## 3. Operational Definitions, Statistical Inference & Pre-Registered Gates

- **Shadow-collapse indicator (locked pre-run, strictly post-hoc scoring):**
  - Primary indicator: `is_shadow = (max_{i != j} <q_i, q_j> > 0.90) & (true_obs_align > 0.98)`, where `true_obs_align` is the mean cosine alignment over **true observed transitions** (`is_true == 1`, or `~betrayed_mask` on post-shock splits). Truth masks are used strictly post-hoc in scoring and never enter any simulator. On clean worlds `true_obs_align == obs_align` identically; on corrupted worlds, using `true_obs_align` prevents successful lie rejection from masking genuine quotient-shadow collapse.
  - Secondary diagnostic: `is_shadow_all_obs = (max_{i != j} <q_i, q_j> > 0.90) & (obs_align > 0.98)` (all-observation alignment) is reported alongside in every summary and Gate 5 diagnostics.
- **Composite accuracy & geometric fidelity:**
  - Arithmetic splits (`eval_a`, `eval_b_*`): `arith_acc = (held_add + held_mul + zshot) / 3`, where `zshot` averages unseen `g(x+1)` and `gx+1` compositions.
  - Non-arithmetic 3D symmetry split (`eval_c`): `group_acc = (held_op0 + held_op1 + zshot) / 3`, where `zshot` averages unseen `R_0 R_1` (`zshot_12`) and `R_1 R_0` (`zshot_21`) compositions; `rel_err = (||R_0^{p_1} - I||_F + ||R_1^{p_2} - I||_F + ||(R_0 R_1)^{p_{12}} - I||_F) / 3` (`(3, 2, 3)` for $A_4$, `(4, 4, 3)` for $S_4$) measures **partial group-relation fidelity** (necessary power relations; not a complete presentation of $S_4$ since commuting quarter-turns $A, B = A^{-1}$ satisfy those three power relations while violating $(A^2 B)^2 = I$). Note that `abelian_so2_infonce` simultaneously enforces commutativity and restricts representation dimension to $D = 2$.
  - Composition overlap diagnostic: exact count and fraction of `zshot` queries whose two constituent true single-step transitions were both individually observed, reported across all evaluation splits.
- **Statistical inference (consistent pooled-mean estimand, explicitly classified asymptotic vs. exact):**
  - Binary paired comparisons (`is_shadow`, `is_shadow_all_obs`): **exact finite-sample two-sided McNemar test** (`exact_two_sided_mcnemar`), exact under discordant-pair sign symmetry (note that with heterogeneous strata, pooled mean equality alone does not imply discordant-pair symmetry; McNemar outputs do not attach `p_exact_mean_diag`).
  - Continuous & multi-query paired world-level comparisons: deterministic 100,000-draw **approximate asymptotic stratified studentized null-centered paired bootstrap** (`approx_stratified_studentized_bootstrap`, stratified by ring/group, testing the pooled mean null $H_0: \frac{1}{n}\sum_i \mathbb{E}[d_i] = 0$, with step-down Holm–Bonferroni multiplicity control `p_holm < 0.01` within each gate).
  - **Approximate calibration transparency:** Studentized bootstrap is asymptotically pivotal rather than finite-sample exact under arbitrary heavy-tailed/rare-atom skewed nulls (Bahadur–Savage). Empirically at nominal $\alpha = 0.01$ (`400` deterministic Monte Carlo trials with `rng = default_rng(123)`, `n_boot = 2000`, `seed = 1000 + t`), `score.paired_studentized_bootstrap` attains rejection rates of `0.005` (symmetric Normal `16+16`), `0.005` (opposing stratum means `+0.5/-0.5`, `16+16`), `0.000` (discrete skewed `80/20`, `16+16`), `0.0275` (continuous skewed `Exp(1)-1`, `16+16`), and `0.0175` (`Exp(1)-1`, `20+20`). To provide an exact finite-sample companion alongside every **bounded bootstrap comparison**, `score.py` also records `p_exact_mean_diag` (exact finite-sample two-sided symmetric-mixture betting e-value valid under the exact pooled mean null $H_0: \frac{1}{n}\sum_i \mathbb{E}[d_i] = 0$ on the natural mathematical bound `bound`: `1.0` for accuracy diffs, `2.0` for cosines/CRT contrasts, `2*sqrt(6)` for $SO(D)$ Frobenius errors up to $D=6$).
  - **Single consistent estimand on zero-variance branches:** Whenever `obs_se <= 1e-15` with nonzero mean, bounded metrics use the **exact two-sided finite-sample bounded-mean e-value** (`lam = 0.95`) on `[-bound, bound]` (testing the exact same pooled mean null), while unbounded ratio metrics return conservative `p_raw = 1.0` (`zero_var_unbounded_inconclusive`) — never switching to a median/sign estimand and never fabricating a `t_stat`.
  - **Huber vs. Tukey qualification:** Because unit-sphere chordal residuals satisfy $r \in [0, 2]$, Huber weights have a structural lower bound of $\delta / 2$. Accordingly, every Huber lie-suppression comparison in Gates 3 and 5 is accompanied by secondary Tukey (`tukey_flow_infonce`, redescending to $0$ beyond $c$) suppression and fidelity diagnostics to distinguish instantaneous redescending outlier rejection from persistent CLR bond memory.
  - Overall study verdict is **`PASS`** if and only if **all 6 gates pass** (strict conjunction); otherwise **`FAIL`**, with every gate and arm reported verbatim.

### Gate 1 — Physics, Conservation, Custody & Numerical Refinement (12/12 required)
1. `min_dF_all >= -1e-7` across every monitored living trajectory (`eval_a` `live_infonce`, `eval_b_corrupt` `live_infonce`, `eval_b_shock` Phase 1 & Phase 2 `live_post_kick` / `live_post_shock`, `eval_c` `live_infonce`).
2. Discrete free-capital telescoping `balance_err < 1e-10`.
3. `max_ortho_err < 1e-12`, `max_det_err < 1e-12`, `max_norm_err < 1e-12`.
4. `restored_k == live_infonce` bit-exact (`0.0`) on Split C (`eval_c_a4`, `eval_c_s4`), and `restored_post_shock == live_post_shock` bit-exact (`0.0`) on Split B shock.
5. Matched causal fork pre-intervention snapshot identity (`0.0`) and exact per-operator sorted `K` identity (`0.0`) on Split C, plus matched pre-shock snapshot `(Q, R, K, F)` identity (`0.0`) on Split B shock.
6. Step-halving refinement (`dt = 0.04 → 0.02`, `steps = 2500 → 5000`) on explicit noncontiguous subset `world_ids = [0, 5, 10, 15]` evaluated **separately** on `eval_b_f19` (`comm_err`) and `eval_c_s4` (`rel_err`): for each family individually, `coarse_vs_eval == 0.0`, `|Δmean_acc| <= 0.02`, `|Δmean_held_align| <= 0.01`, `|Δmean_err| <= 0.05`, and `fine_min_dF >= -1e-7`.

### Gate 2 — Composite Arithmetic Shadow-Collapse Immunity (`20 Z_15 SO(6) + 20 Z_21 SO(9)` + `16 F_17` prime control)
1. Pooled composite `live_infonce` `arith_acc >= 0.90` AND `shadow_rate <= 0.05`.
2. `live_infonce` beats `frozen_k_infonce` and `abelian_so2_infonce` on pooled composite `arith_acc` (`p_holm < 0.01`).
3. `live_infonce` achieves strictly positive CRT residue contrasts on both prime factors of both rings: `z15 crt_mod3 > 0`, `z15 crt_mod5 > 0`, `z21 crt_mod3 > 0`, `z21 crt_mod7 > 0` (`p_holm < 0.01`).
4. `live_infonce` achieves strictly lower pooled composite `max_offdiag_cos` than R-X9's `live_nematic` (`live_nematic - live_infonce > 0`, `p_holm < 0.01`).
5. Prime control `F_17`: `SO(9)` `arith_acc >= 0.95`, `SO(6)` `arith_acc < 0.80`, and paired `SO(9) > SO(6)` on `arith_acc` (`p_holm < 0.01`).
*(Secondary diagnostics reported alongside: paired `live_infonce` vs `live_nematic` composite `arith_acc` and `is_shadow` McNemar.)*

### Gate 3 — Corrupted Prime Fields (`16 F_13 + 16 F_19`, `frac_lie = 0.25`)
1. `live_infonce` `arith_acc >= 0.92`, `g_exact >= 0.90`, `abelian_so2_infonce` `g_exact < 0.10`.
2. `live_infonce` beats all 6 classical/ablated controls (`transition_table`, `huber_irls_procrustes`, `tukey_irls_procrustes`, `frozen_k_infonce`, `ungated_clr_infonce`, `abelian_so2_infonce`) on `arith_acc` (`p_holm < 0.01`).
3. `live_infonce` beats matched `huber_flow_infonce` on BOTH Yang–Mills commutator fidelity (`comm_err`) AND lie-weight suppression (`W_lie / W_true`, both `p_holm < 0.01`; Huber's structural $\delta/2$ residual-weight floor is qualified alongside Tukey redescending diagnostics).
*(Secondary diagnostics reported transparently: paired `arith_acc` vs `huber_flow_infonce`, `tukey_flow_infonce`, and `live_nematic`; `comm_err` & `max_offdiag_cos` vs `live_nematic`; `comm_err` & `lie_weight_ratio` vs `tukey_flow_infonce`.)*

### Gate 4 — Online Perturbation Self-Healing & Immune Betrayal Cauterization (32 Clean Settled Prime Crystals)
1. Clean Phase-1 crystals settle to `arith_acc >= 0.98`, `comm_err <= 0.05` (with pre-shock $K$ of the uniformly selected betrayed edges archived verbatim).
2. **Fork 4a (Violent Curvature Kick `eps = 2.0`):** `live_post_kick` recovers to `arith_acc >= 0.95`, `comm_err <= 0.15`, and beats `frozen_r_post_kick` on both `arith_acc` and `comm_err` (`p_holm < 0.01`).
3. **Fork 4b (Online 2-Edge Betrayal Shock — 1 uniformly selected clean edge/op from bit-identical pre-shock state):**
   - `live_post_shock` beats `frozen_k_post_shock` AND `ungated_clr_post_shock` on BOTH post-shock `arith_acc` AND post-shock `comm_err` (`p_holm < 0.01`).
   - `live_post_shock` beats `huber_post_shock` on post-shock `comm_err` AND betrayed-bond cauterization ratio `W_betrayed / W_true` (`p_holm < 0.01`).
*(Secondary diagnostic: `live_post_shock` vs `huber_post_shock` on post-shock `arith_acc`.)*

### Gate 5 — Beyond Arithmetic: Emergent 3D Symmetry Crystals (`20 A_4 SO(3) + 20 S_4 SO(6)`, `frac_lie = 0.25`)
1. `live_infonce` achieves pooled `group_acc >= 0.92` (`>= 0.90` on both `A_4` and `S_4`) and `shadow_rate <= 0.05`.
2. **Shadow-Collapse Elimination vs. Nematic (`live_infonce` vs `live_nematic`):** beats `live_nematic` on pooled `group_acc`, `shadow_rate` (exact two-sided McNemar on true-edge `is_shadow`), AND `max_offdiag_cos` separation (all `p_holm < 0.01`).
3. **Non-Abelian Necessity & Lie Immunity:** beats `abelian_so2_infonce` (`nonabelian_comm = 0`, also reducing dimension to $D=2$), `frozen_k_infonce`, `ungated_clr_infonce`, `transition_table`, `huber_irls_procrustes`, `tukey_irls_procrustes`, and `tukey_flow_infonce` on pooled `group_acc` (`p_holm < 0.01`).
4. **Dynamic CLR vs. Memoryless `huber_flow_infonce` in 3D Space:** beats `huber_flow_infonce` on partial group-relation fidelity (`rel_err`) AND lie-weight suppression (`W_lie / W_true`, both `p_holm < 0.01`).
*(Secondary diagnostics: `live_infonce` vs `huber_flow_infonce` on `group_acc`; `rel_err` & `lie_weight_ratio` vs `tukey_flow_infonce`; `is_shadow_all_obs` exact McNemar vs `live_nematic`.)*

### Gate 6 — Causal Bond Memory in Emergent 3D Symmetry (Matched Step-1250 Fork on `20 A_4 + 20 S_4`)
1. `live_infonce` achieves `AUC_K >= 0.90` and `W_lie / W_true <= 0.15`.
2. Sharing bit-identical step-1250 `(Q, R, K, F)` (winning restart selected strictly from pre-intervention `F_at_int`) and exact per-operator sorted `K`:
   - `live_fork` beats `scrambled_k_held` on `group_acc` (`p_holm < 0.01`).
   - `preserved_k_held` beats `scrambled_k_held` on BOTH `group_acc` AND `rel_err` (`p_holm < 0.01`).
