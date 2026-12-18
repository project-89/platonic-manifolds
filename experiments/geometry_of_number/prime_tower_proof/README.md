# R-X11 Formal Proof Packet (`PrimeTower.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` (`32` declarations, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`, Foundation pin `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).

## Scope

[PrimeTower.lean](PrimeTower.lean) imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` directly and proves the algebraic, geometric, thermodynamic, and continuous-time foundations for Experiment **R-X11 ("The Open Multi-Prime Tower & Non-Compact Affine Scale Emergence")**:

1. **Gap 1 — Non-Compact Affine/Hyperbolic Log-Scale Rigidity (`AffPlus`):**
   - `affine_clash_forces_exact_log_prime`: Inside $\mathrm{Aff}^+(\mathbb{R}) \subset PSL(2,\mathbb{R})$, the single commutation clash $g_M \circ g_S = g_S^p \circ g_M$ ($p \ge 2$, $g_S.b \neq 0$) forces $g_S.\lambda = 0$ (pure parabolic shift) and $g_M.\lambda = \log p$ uniquely — with zero supplied order clues, zero logarithms, and zero free scale constant.
   - `affine_full_gauge_invariance_of_log_scale`: The hyperbolic log-scale $\lambda$ is identically invariant under conjugation by every invertible affine map $u \mapsto \alpha u + \beta$ ($\alpha \neq 0$, including sign flips $\alpha < 0$).
   - `affine_commuting_primes_unique_zero_and_number_line`: Commuting prime dilations $g_P \circ g_Q = g_Q \circ g_P$ pin a unique shared fixed point $u_0 = -g_P.b/(p-1) = -g_Q.b/(q-1)$ (the emergent zero), forcing $(u_n - u_0)/g_S.b = n$ for every $n \ge 1$.
   - `compact_ortho_zero_log_det_obstruction`: Every compact orthogonal matrix $R^\top R = I$ satisfies $|\det R| = 1$ and $\log|\det R| = 0$, explaining why compact $SO(D)$ rotations cannot directly carry nonzero hyperbolic dilation $\log p$.
2. **Gap 2 — Primorial Tower Quotient Blindness, Chebyshev InfoNCE Law & Constructive $SO(8)$ 3-Prime Witness:**
   - `primorial_modProj_regular` and `primorial_tower_chebyshev_infonce_law`: Every modular projection $\mathbb{Z}/(pP)\mathbb{Z} \to \mathbb{Z}/P\mathbb{Z}$ is a regular $p$-to-$1$ quotient map leaving `meanVec`, `nematicCov`, and $\mathrm{PR}(G)$ invariant while full log-sum-exp InfoNCE penalizes erasure by $\ge (pP)\frac{\gamma_d}{\beta}(\log p - \log(1+(pP-1)e^{\beta(c_{\max}-1)}))$, summing additively across $P_3 = 2\cdot 3\cdot 5 = 30$ to Chebyshev's $\vartheta(5) = \log 2 + \log 3 + \log 5$ (an exact algebraic consequence of unique factorization and $\log(ab)=\log a+\log b$, not a proof of the Prime Number Theorem).
   - `RAdd30_ortho`, `RMul7_30_ortho`, `RMul11_30_ortho`, `primorial30_multipliers_commute`, `primorial30_mul7_twist`, `primorial30_mul11_twist`, `primorial30_nonabelian_both`, and `Q30_unit_and_exact_transport`: Constructive orthogonal $O(8)$ 3-prime witness for $\mathbb{Z}/30\mathbb{Z} = \mathbb{Z}_2 \times \mathbb{Z}_3 \times \mathbb{Z}_5$ (`Rᵀ R = I`, with $\det = +1$ by explicit block structure; orthogonality, commutation, non-abelian twists, and exact unit-sphere transport are proved in Lean) with commuting prime multipliers $\times 7, \times 11$ clashing non-commutatively with shared $+1$ on all 30 elements simultaneously.
3. **Living Non-Compact $\mathrm{Aff}^+(\mathbb{R})$ + Foundation CLR + 1D InfoNCE Ascent & Cauterization:**
   - `abs_affEdgeAlign_le_one`, `affInfoNCE_shadow_gap`, `affine_living_clr_ascent_pointwise`, `affine_living_clr_ascent_on_interval`: Exact continuous-time 3-sector (`u`, `λ`, `b`, Foundation CLR `K`, 1D InfoNCE) ascent $\dot F_{\mathrm{aff}} \ge 0$ with $K_e(t) > 0$ and `MonotoneOn` on $[0, T]$ discharged automatically via `JointCoherenceAscent.clr_coupling_pos`.
   - `affine_lie_cauterization_radius`: Exact closed-form lie-cauterization residual threshold $\delta_e^2 \ge \sigma^2(r - 4)/(r + 4) \iff c_e \le 4/r \implies \mathrm{clrDrift} < 0$.
4. **2D Conformal Unimodular $SL(2,\mathbb{R})$ Living CLR + 2D InfoNCE Ascent (Exact Simulator ODE):**
   - `sl2Mat_det` and `sl2_residual_zero_iff_affApply`: The upper-triangular unimodular $SL(2,\mathbb{R})$ matrix $\begin{pmatrix}e^{\lambda/2} & \tilde{b}\\ 0 & e^{-\lambda/2}\end{pmatrix}$ ($\tilde{b} = e^{-\lambda/2} b$) satisfies $\det = 1$ identically, and `sl2_residual_zero_iff_affApply` proves that its real-line symplectic residual vanishes iff $x_{\mathrm{dst}} = e^\lambda x_{\mathrm{src}} + b$ (with the transverse $y$-residual vanishing iff $y_{\mathrm{dst}} = e^\lambda y_{\mathrm{src}}$ by elementary algebra).
   - `abs_confEdgeAlign_le_one`, `conformal_sl2_living_clr_ascent_pointwise`, `conformal_sl2_living_clr_ascent_on_interval`, and `conformal_sl2_living_clr_ascent_on_interval_schedule`: Exact continuous-time 5-sector (`x`, `y`, `λ`, $\tilde{b}$, Foundation CLR `K`, 2D InfoNCE, transverse harmonic settling $-\frac{\gamma_y}{2}\sum y_i^2$) ascent $\dot F_{\mathrm{conf}} \ge 0$ with $K_e(t) > 0$ and `MonotoneOn` on $[0, T]$ for both constant $\eta_K \ge 0$ and arbitrary bounded nonnegative time-dependent schedules $0 \le \eta_K(t) \le \eta_{\max}$ (covering the implemented soft-start schedule directly).
   - **Additive Maintenance Normalization Note:** `Foundation.JointCoherenceAscent.clrCost` integrates `clrCostSlope` from lower limit $1$, whereas the Python simulator `clr_cost_exact` integrates from $0$. Since $\Phi_{\mathrm{Py}}(K) = \Phi_{\mathrm{Lean}}(K) + \Phi_{\mathrm{Py}}(1)$, absolute capital values differ by an exact state-independent constant $E \cdot \Phi_{\mathrm{Py}}(1)$ while all derivatives, gradients, capital differences $\Delta F$, and balance integrals $\int \dot F\,dt$ agree identically.

## Replay

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/prime_tower_proof/check.py --foundation /path/to/foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/prime_tower_proof/check.py --foundation /path/to/foundation
```
