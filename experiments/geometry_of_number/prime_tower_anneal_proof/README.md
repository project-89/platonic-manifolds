# R-X12 Formal Proof Packet (`PrimeTowerAnneal.lean`)

**Evidence Tier:** `PROVEN (Lean 4) · Conditional` (`17` declarations verified, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`, pinned against Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).

## What Is Proved

1. **Quadratic Fiber Perturbation Bound & Compact Basin-Annealing Open-System First Law:**
   - `edge_perturbation_quad_le_two_deg`: For $K_e \ge 0$ and orthogonal $R_a^\top R_a = I$, $\sum_e K_e \|v_{\mathrm{dst}(e)} - R_{\mathrm{op}(e)} v_{\mathrm{src}(e)}\|^2 \le 2 \sum_i D_i(K) \|v_i\|^2$.
   - `cluster_pairwise_diff_sq_sum` & `infonce_fiber_destabilization_curvature`: For any nonempty finite cluster $C$ and zero-sum vector $\sum_{i \in C} v_i = 0$, $(\gamma_d p_C / |C|)\sum_{i,j \in C} \|v_i - v_j\|^2 = 2\gamma_d p_C \sum_{i \in C} \|v_i\|^2$.
   - `quotient_shadow_instability_criterion`: Sufficient bound on the supplied quadratic expression: whenever $\forall i,\, D_i(K) < \gamma_d p_C$ and $v \ne 0$, $2\gamma_d p_C \sum_i \|v_i\|^2 - \sum_e K_e \|v_{\mathrm{dst}(e)} - R_{\mathrm{op}(e)} v_{\mathrm{src}(e)}\|^2 > 0$. This does **not** prove a converse stability statement when $\gamma_d p_C \le D_i(K)$ and does **not** expand the full constrained Hessian of `faithfulGaugeCapital`; empirical escape from partial quotient shadows at R-X12's annealing amplitudes is tested as a hypothesis in Gates 2 and 6.
   - `compact_annealing_first_law_pointwise` & `compact_annealing_interval_pos_and_post_cool_ascent`: Exact open-system first law $\frac{dF}{dt} = \mathcal{D}_{\mathrm{auto}} + \dot W_{\gamma_d}$ with $\mathcal{D}_{\mathrm{auto}} \ge 0$, $\dot W_{\gamma_d} = -\frac{\dot\gamma_d}{\beta}\sum_i \log P_i(Q)$, automatic $K_e(t) > 0$ on $[0, T]$ under bounded nonnegative schedules $0 \le \eta_K(t) \le \eta_{\max}$, and nondecreasing capital (`MonotoneOn`) with zero explicit cooling work on $[T_{\mathrm{cool}}, T]$.

2. **Non-Compact Conformal `SL(2, R)` Scale-Width Cooling & Long-Range Capture:**
   - `conformal_align_sigma_deriv`: Exact derivative $\frac{\partial}{\partial\sigma}\frac{\sigma^2 - d^2}{\sigma^2 + d^2} = \frac{4\sigma d^2}{(\sigma^2 + d^2)^2} \ge 0$.
   - `conformal_capture_force_broad_dominates`: For $0 < \sigma_{\mathrm{cold}} < \sigma_{\mathrm{hot}}$ and every $d > 0$ with $d^2 > \sigma_{\mathrm{cold}}\sigma_{\mathrm{hot}}$, the broad conformal capture force strictly exceeds the narrow force.
   - `conformal_scale_cooling_first_law_pointwise` & `conformal_scale_cooling_interval_pos_and_post_cool_ascent`: Exact open-system first law $\frac{dF_{\mathrm{conf}}}{dt} = \mathcal{D}_{\mathrm{auto}} + \dot W_\sigma$ with $\mathcal{D}_{\mathrm{auto}} \ge 0$, $\dot W_\sigma = \dot\sigma \sum_e K_e \frac{4\sigma d_e^2}{(\sigma^2 + d_e^2)^2}$, automatic $K_e(t) > 0$ on $[0, T]$, and nondecreasing capital (`MonotoneOn`) with zero explicit cooling work on $[T_{\mathrm{cool}}, T]$ where $\sigma(t) \equiv \sigma_{\mathrm{cold}}$ (even while $\eta_K(t) \ge 0$ may continue ramping).

3. **Explicit Parity-Lift Embedding (`O(4) ↪ SO(5)`) & Product-Bundle Fiber Spawning:**
   - `z5_doubling_matrix_orth_and_det_neg_one`: Explicit 4D real orthogonal matrix `M2_Z5` representing $x \mapsto 2x \pmod 5$ satisfies $M_2^\top M_2 = I$ and $\det M_2 = -1$.
   - `block_direct_sum_det_obstruction_d8`: Any block-direct sum $R_{\mathrm{old}} \oplus U_{\mathrm{new}}$ with $\det R_{\mathrm{old}} = +1$ and $\det U_{\mathrm{new}} = -1$ has $\det = -1 \ne +1$ (lying outside $SO(8)$).
   - `o4_parity_lift_embeds_in_so5` & `so4_times_o4_embeds_in_so9`: Every $U \in O(4)$ embeds into $SO(5)$ via $U \oplus (\det U)$ with exact orthogonality and $\det = +1$, giving $R_{\mathrm{old}} \oplus (U \oplus \det U) \in SO(9)$ for any $R_{\mathrm{old}} \in SO(4), U \in O(4)$. These establish the explicit matrix obstruction and orthogonal embedding, without classifying all faithful representations or proving ODE convergence.
   - `product_sphere_norm_invariance`, `product_bundle_site_and_gauge_dissipation_nonneg`, & `product_bundle_zero_work_handoff_unit_sphere`: Exact individual fiber squared-norm invariance along `productTangProj`, nonnegative projected site and block-gauge dissipation terms for $\mu_{\mathrm{old}}, \mu_{\mathrm{new}}, \eta_R \ge 0$, and the unit-sphere embedding identity $\|P_{\mathrm{old}} q\|^2 = \tfrac{1}{2} \land \|P_{\mathrm{new}} q\|^2 = \tfrac{1}{2} \implies \|q\|^2 = 1$ (zero radial renormalization jump at release; numerical capital continuity is audited separately in Gate 1).

## Honest Scope
Continuous-time differential statements hold along smooth solutions of the stated ODEs; discrete RK2 accuracy, numerical handoff continuity, and work balance are audited in Gate 1 of R-X12. None of these theorems claim PNT, RH, nontrivial zeta zeros, stability converses, or global convergence from arbitrary seeds.

## Replay Verification

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/prime_tower_anneal_proof/check.py --foundation /path/to/foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/prime_tower_anneal_proof/check.py --foundation /path/to/foundation
```
