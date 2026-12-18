# Experiment R-X11 Pre-Registered Protocol: The Open Multi-Prime Tower & Non-Compact Affine Scale Emergence

**Status:** Pre-registered specification (locked before confirmatory execution).  
**Evidence Targets:** `PROVEN (Lean 4)` ([PrimeTower.lean](../prime_tower_proof/PrimeTower.lean), `32` declarations, `0 sorry`, standard axioms only, Foundation pin `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`) + `MEASURED (Audited)` (this 6-gate empirical suite).  
**Core Principle:** Pure coupled-oscillator geometry (`dK/dt ≠ 0`, Foundation CLR + InfoNCE) — zero neural networks, zero backpropagation, zero labels, zero supplied integer ordering, zero supplied logarithms.

---

## 1. Scientific Scope & Explicit Boundaries

R-X11 tests Gaps 1–3 of [PRIME_MANIFOLD_ROADMAP.md](../../../docs/geometry_of_number/PRIME_MANIFOLD_ROADMAP.md):
1. **Gap 1 (Non-Compact Affine/Hyperbolic Scale Emergence):** On an open, unmodularized integer window $\{1, \dots, 30\}$ (no wrap-around, no vertex labels, no order clues, no logarithms, with $25\%$ planted lies), does a living 2D conformal unimodular $SL(2,\mathbb{R})$ lattice ($\mathrm{Aff}^+(\mathbb{R}) \subset SL(2,\mathbb{R})$) coupled to Foundation CLR and 2D InfoNCE spontaneously recover $\lambda_{+k} \approx 0$, $\lambda_{\times p} \approx \log p$ ($p \in \{2,3,5\}$), the unique emergent zero $u_0$, $100\%$ open integer ordering, and held-out/composite transitions — while compact $SO(8)$ ($\log|\det R| = 0$), multiplicative-only ablations (removing $+1,+2,+3$), static frozen-$K$, ungated CLR, and classical IRLS baselines fail?
2. **Gap 2 (3-Prime Primorial Tower $\mathbb{Z}/30\mathbb{Z} = \mathbb{Z}_2 \times \mathbb{Z}_3 \times \mathbb{Z}_5$ in $SO(8)$):** With one shared $+1$ and two simultaneous commuting prime multipliers ($\times 7, \times 11$) under clean and $20\%$-corrupted transitions, does living Foundation CLR + full InfoNCE recover the faithful 3-prime crystal and unseen cross-prime composition $M_7(M_{11}(x)) = 17x$, while Nematic/PR dispersion collapses into quotient shadows (`ΔPR = 0` blindness), abelian $SO(2)^4$ fails the non-abelian twist, and static/ungated/table baselines degrade?
3. **Gap 3 (Online Dynamic Prime-Fiber Spawning $\mathbb{Z}_6 \to \mathbb{Z}_{30}$):** When a settled $\mathbb{Z}_6$ crystal in $SO(4)$ encounters a newly arriving prime $p = 5$ refining every vertex into a 5-fold fiber, does `PR(G)` remain invariant to Float64 roundoff (`ΔPR = 0`) while excess InfoNCE collision tension jumps by exact $+\tau \log 5$ (automatically triggering non-destructive orthogonal dimension growth $D = 4 \to 8$ that outperforms frozen $D = 4$ / Nematic-trigger ablations and preserves the original $\mathbb{Z}_6$ subspace far better than a cold $D = 8$ restart)?
4. **Joint Adelic Crystal ($\mathrm{Aff}^+(\mathbb{R}) \times SO(8)$):** On $\{1,\dots,30\}$ under $20\%$ planted lies, can one living lattice simultaneously share Foundation CLR bonds across the Archimedean place ($\mathrm{Aff}^+(\mathbb{R})$) and finite primorial places ($SO(8)$ for $\mathbb{Z}_2 \times \mathbb{Z}_3 \times \mathbb{Z}_5$), recovering $\lambda_p \approx \log p$, open ordering, and finite-place transport together?

**Explicit Non-Claims:** R-X11 does **not** prove or test the Prime Number Theorem, the Riemann Hypothesis, or non-trivial Riemann zeta zeros. The Chebyshev sum $\log 30 = \log 2 + \log 3 + \log 5$ proved in `PrimeTower.lean` is an exact finite algebraic identity of unique factorization and $\log(ab)=\log a+\log b$.

---

## 2. Governing Living-Lattice Equations (1-to-1 with `PrimeTower.lean`)

### 2.1 Foundation CLR Bond Law (All Living Arms)
Every living edge coupling $K_e(t) > 0$ obeys the Foundation alignment-coupled CLR ODE (`Foundation.Rung0_Substrate.JointCoherenceAscent`):
$$\dot K_e = \eta_K(t)\,\bigl(R_0(K_e)\,c_e - \tfrac{2}{r}K_e\bigr), \qquad R_0(K) = \frac{I_1(K)}{I_0(K)}, \qquad \Phi_r(K) = \int_0^K \frac{2s}{r\,R_0(s)}\,ds,$$
with bounded non-negative mobility $0 \le \eta_K(t) \le \eta_{\max}$ (contributing zero external work). Because $|c_e| \le 1$, positivity $K_e(t) > 0$ and monotone ascent $\dot F \ge 0$ on $[0, T]$ hold identically for both constant and bounded time-dependent schedules (`PrimeTower.conformal_sl2_living_clr_ascent_on_interval_schedule`). Note on additive normalization: `Foundation.JointCoherenceAscent.clrCost` integrates from lower limit $1$ whereas Python's `clr_cost_exact` integrates from $0$, shifting absolute capital by the state-independent constant $E\cdot\Phi_r(1)$ while preserving every gradient, $\Delta F$, and $\int \dot F\,dt$ identically.

**Corruption Denominator Convention:** In every corrupted world generator (`worlds.py`), `frac_lie` specifies added false transitions as a fraction of observed true edges ($n_{\mathrm{lie}} = \mathrm{round}(\mathrm{frac\_lie}\cdot n_{\mathrm{obs,true}})$), shuffled uniformly with the true edges so false shares of total observed edges are $14/86$ ($16.3\%$) on Gate 2 compact, $24/122$ ($19.7\%$) on Gate 4/5 open windows, and $29/179$ ($16.2\%$) on Gate 6 joint adelic worlds.

### 2.2 Compact Primorial Sector ($SO(D)$ on $S^{D-1}$)
For vertices $q_i \in S^{D-1}$ and orthogonal operators $R_a \in SO(D)$, edge alignment is $c_e = q_{\mathrm{dst}}^\top R_{\mathrm{op}} q_{\mathrm{src}} \in [-1, 1]$ and free coherence capital is:
$$F_{\mathrm{comp}}(Q, R, K) = \sum_{e} \bigl(K_e c_e - \Phi_r(K_e)\bigr) - \frac{\gamma_1}{2}\Bigl\|\sum_i q_i\Bigr\|^2 - \frac{\gamma_2}{4N}\sum_{i,j}(q_i^\top q_j)^2 - \frac{\gamma_d}{\beta}\sum_i \log\!\left(\frac{1}{N}\sum_j e^{\beta\,q_i^\top q_j}\right).$$
Constants: $r = 5.0$, $\eta_R = 0.50$, $\eta_K = 0.18$ (zero-schedule constant Foundation CLR mobility matching `FaithfulGaugeCoherenceCapital.lean`, with soft-start schedule reported as exploratory ablation), $\gamma_1 = 0.05$, $\gamma_2 = 0.25$, $\gamma_d = 0.50$, $\beta = 10.0$, $K_0 = 0.80$, $\Delta t = 0.04$. Integration uses midpoint RK2 with exact unit-sphere normalization and $SO(D)$ Cayley retraction.

### 2.3 Non-Compact 2D Conformal Unimodular $SL(2,\mathbb{R})$ Sector ($\mathrm{Aff}^+(\mathbb{R})$ on $\mathbb{C}$)
For conformal vertex coordinates $z_i = (x_i, y_i) \in \mathbb{R}^2$ and operators $(\lambda_a, \tilde b_a)$ representing $z_{\mathrm{dst}} = e^{\lambda_a} z_{\mathrm{src}} + b_a$ with $b_a = e^{\lambda_a/2}\tilde b_a$, the unimodular $SL(2,\mathbb{R})$ symplectic residuals are:
$$\delta_{x,e} = e^{-\lambda_a/2}x_{\mathrm{dst}} - e^{\lambda_a/2}x_{\mathrm{src}} - \tilde b_a, \qquad \delta_{y,e} = e^{-\lambda_a/2}y_{\mathrm{dst}} - e^{\lambda_a/2}y_{\mathrm{src}}, \qquad c_e = \frac{\sigma^2 - (\delta_{x,e}^2 + \delta_{y,e}^2)}{\sigma^2 + (\delta_{x,e}^2 + \delta_{y,e}^2)} \in (-1, 1].$$
Free coherence capital (`PrimeTower.confFreeCapital`):
$$F_{\mathrm{conf}}(x,y,\lambda,\tilde b,K) = \sum_e\bigl(K_e c_e - \Phi_r(K_e)\bigr) - \frac{\gamma_1}{2}\Bigl(\sum_i x_i\Bigr)^2 - \frac{\gamma_v}{4}\Bigl(\frac{1}{N}\sum_i x_i^2 - 1\Bigr)^2 - \frac{\gamma_y}{2}\sum_i y_i^2 - \tau\sum_i \log\!\left(\frac{1}{N}\sum_j e^{-\beta((x_i-x_j)^2+(y_i-y_j)^2)}\right).$$
Constants: $r = 4.8$, $\sigma = 0.32$, $\eta_u = 0.10$, $\eta_\lambda = 0.10$, $\eta_b = 0.10$, $\eta_K = 0.25$, $\gamma_1 = 0.20$, $\gamma_v = 8.0$, $\gamma_y = 1.5$, $\tau = 0.45$, $\beta = 350.0$, $K_0 = 0.80$, $\Delta t = 0.010$, $S = 7000$, $R_{\mathrm{batch}} = 8$, soft-start $\eta_K(s) = 0$ for $s < 0.30 S$ then linear ramp over $0.20 S$ to $\eta_K$ (evaluated at $t_k$ and $t_k + \frac{1}{2}\Delta t$ for 2nd-order midpoint RK2). Unclipped $\lambda$ ODE (verified $\max|\lambda| < 3.0$).

### 2.4 Joint Adelic Sector ($\mathrm{Aff}^+(\mathbb{R}) \times SO(8)$)
Shared open additive edges $e \in E_{\mathrm{sh}}$ (`+1, +2, +3`) couple both places via one shared living CLR bond $K_e$ with joint alignment $c_e^{\mathrm{adelic}} = \frac{1}{2}(c_e^{(\infty)} + c_e^{(\mathrm{fin})}) \in [-1, 1]$ and un-halved shared bond capital $2[K_e c_e^{\mathrm{adelic}} - \Phi_r(K_e)]$, plus Archimedean prime edges $E_\infty$ (`×2, ×3, ×5`) and finite-place coprime edges $E_{\mathrm{fin}}$ (`×7, ×11 mod 30`). Parameters: $r = 5.0$, $\sigma = 0.32$, $\tau_a = 0.42$, $\beta_a = 350.0$, $\gamma_{1,a} = 0.20$, $\gamma_{v,a} = 8.0$, $\gamma_{y,a} = 1.5$, $\gamma_{1,f} = 0.05$, $\gamma_{2,f} = 0.25$, $\gamma_{d,f} = 0.50$, $\beta_f = 10.0$, $\eta_u = 0.10$, $\eta_\lambda = 0.10$, $\eta_b = 0.10$, $\eta_Q = 3.0$, $\eta_R = 1.5$, $\eta_K = 0.25$, $\Delta t = 0.010$, $S = 6000$, $R_{\mathrm{batch}} = 6$.

---

## 3. Strictly Disjoint Seed Splits

- **Development / Calibration / Smoke Split (NEVER used in production):** `DEV_SEEDS = 490001..490010`.
- **Production Confirmatory Split (`106` strictly disjoint seeds `400001..400106`):**
  - Gate 1 Compact Audit (`n = 3`): `400001..400003`
  - Gate 1 Conformal Audit (`n = 3`): `400004..400006`
  - Gate 2 Clean $\mathbb{Z}_{30}$ (`n = 16`): `400007..400022`
  - Gate 2 Corrupted $\mathbb{Z}_{30}$ ($20\%$ lies, `n = 20`): `400023..400042`
  - Gate 3 Online Spawning $\mathbb{Z}_6 \to \mathbb{Z}_{30}$ (`n = 20`): `400043..400062`
  - Gate 4 Clean Open $W=30$ Diagnostic (`n = 8`): `400063..400070`
  - Gate 4 & Gate 5 Corrupted Open $W=30$ ($25\%$ lies) + Causal Bond-Memory Fork (`n = 20`): `400071..400090`
  - Gate 6 Joint Adelic Crystal ($20\%$ lies, `n = 16`): `400091..400106`

---

## 4. Statistical Inference & Multiple-Testing Control

For every paired confirmatory comparison $(X_i, Y_i)_{i=1}^n$ (where $d_i = X_i - Y_i$, orientation always higher-is-better, or $d_i = Y_i - X_i$ for error metrics):
1. **Primary finite-sample exact test (zero symmetry or normality assumption, zero degeneracy failure):** One-sided exact binomial sign test on paired world wins ($H_0: \mathbb{P}(d_i > 0 \mid d_i \neq 0) \le \frac{1}{2}$), with Holm–Bonferroni correction across all confirmatory comparisons within each gate ($p_{\mathrm{Holm}} < 0.01$).
2. **Paired effect-size interval:** Deterministic non-parametric percentile bootstrap ($10{,}000$ resamples, fixed seed derived from comparison name) requiring $\mathrm{CI}_{95,\mathrm{lo}} > 0$ AND mean paired gain $\bar d \ge \delta_{\mathrm{gate}}$.
3. **Diagnostic companion:** One-sided exact/normal Wilcoxon signed-rank $p$-value reported alongside every comparison.

---

## 5. Pre-Registered Gates & Falsification Conditions

- **Gate 1 (Physics Fidelity, Balance, Restoration & $\Delta t \to \Delta t/2$ Refinement):** On all $3$ compact + $3$ conformal audit worlds: $\min \Delta F \ge -10^{-6}$, $\min K > 0$, compact `ortho_err`, `det_err` $\le 10^{-11}$, `norm_err` $\le 10^{-12}$, conformal $\max|\det S_a - 1| \le 10^{-12}$ and $\max|\lambda| < 3.0$, continuous-discrete balance residual $|\Delta F - \int \dot F\,dt|/(|\Delta F|+1) \le 10^{-2}$, literal restoration diff $= 0.0$, and midpoint refinement convergence ratio $\mathrm{err}(\Delta t/2, \Delta t/4)/\mathrm{err}(\Delta t, \Delta t/2) < 0.50$ with held-out prediction agreement $\ge 0.95$.
- **Gate 2 (Compact 3-Prime Tower $\mathbb{Z}_{30}$ in $SO(8)$):**
  - Clean (`n = 16`): `live_infonce` mean held-out $\ge 0.90$, unseen composition $M_7 M_{11}(x) = 17x$ accuracy $\ge 0.90$, beats `abelian_so2_infonce` ($p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$, $\bar d \ge 0.20$). Also reports coefficient-matched `live_nematic` ($\gamma_2 = 0.25, \gamma_d = 0$) and strong `live_nematic_strong` ($\gamma_2 = 1.0, \gamma_d = 0$) on clean $\mathbb{Z}_{30}$ transparently.
  - Corrupted ($20\%$ added lies, `n = 20`): `live_infonce` mean held-out $\ge 0.85$, unseen composition $\ge 0.85$, mean $W_{\mathrm{lie}}/W_{\mathrm{true}} \le 0.15$, beats `{live_nematic (coefficient-matched), frozen_k_infonce, ungated_clr_infonce, abelian_so2_infonce, transition_table}` on held-out accuracy ($p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$, $\bar d \ge 0.10$). Also reports `{live_nematic_strong, live_infonce_soft_clr, huber_flow_infonce, tukey_flow_infonce, huber_irls_procrustes}` transparently.
- **Gate 3 (Online Prime-Fiber Spawning $\mathbb{Z}_6 \to \mathbb{Z}_{30}$, `n = 20`):**
  - Exact trigger theorems on $20/20$ worlds: $\max|\Delta\mathrm{PR}| \le 10^{-11}$ (Nematic trigger fires $0/20$); $\max|\Delta\mathrm{InfoNCE}_{\mathrm{excess}} - \tau\log 5| \le 10^{-11}$ (InfoNCE trigger fires $20/20$). Both trigger-gated arms (`live_infonce_spawn` and `nematic_trigger_ablation`) genuinely branch on their respective trigger decisions, and both $D=4\to 8$ and $D=4$ inherit identical data-derived $\mathbb{Z}_6$ quotient operators fitted solely from observed Stage-2 transitions.
  - `live_infonce_spawn` beats `{frozen_dim_d4, nematic_trigger_ablation}` on held-out $\mathbb{Z}_{30}$ accuracy ($p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$, $\bar d \ge 0.30$) AND beats `cold_start_d8` on fixed-subspace $\mathbb{Z}_6$ retention $r_{\mathrm{retain}}$ ($p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$, $\bar d \ge 0.30$, mean $r_{\mathrm{retain}} \ge 0.70$).
- **Gate 4 (Open Integer Window $W=30$ under 2D Conformal $SL(2,\mathbb{R})$):**
  - Clean diagnostic (`n = 8`): mean `order_acc` $\ge 0.98$, `held_acc` $\ge 0.90$, `lam_max_err` $\le 0.12$, uncapped hidden-zero agreement `zero_spread_units` $\le 0.50$ (fallback $W$ only if fewer than 3 prime dilations are non-degenerate $|\exp(\lambda_p)-1| > 10^{-2}$), uncapped integer reconstruction `n_hat_mae` $\le 1.50$, `max|y|` $\le 0.01$.
  - Corrupted ($25\%$ added lies, `n = 20`): `live_conf_sl2` achieves mean `order_acc` $\ge 0.92$, `held_acc` $\ge 0.75$, `lam_max_err` $\le 0.25$, `zero_spread_units` $\le 1.50$, `n_hat_mae` $\le 2.50$, $W_{\mathrm{lie}}/W_{\mathrm{true}} \le 0.25$, `max|y|` $\le 0.08$; beats `{frozen_k_sl2, ungated_clr_sl2, irls_aff}` on overall held-out accuracy (`held_acc`), beats `mult_only_no_s` on commensurate multiplicative held-out accuracy (`held_mult`), and beats `compact_so8_open` on commensurate unseen composite multiplication accuracy (`comp_acc` over `×4, ×6, ×9, ×10, ×15, ×25`) ($p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$, $\bar d \ge 0.15$ each); AND beats `{frozen_k_sl2, ungated_clr_sl2, mult_only_no_s}` on log-scale error reduction (`lam_max_err`, and `lam_prime_err` against `mult_only_no_s`; $p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$). Also reports `compact_so8_open` structural $\log|\det R|=0$ readout, overall/multiplicative held-out diagnostics, missing-op `mult_only_no_s` diagnostic, and `{huber_sl2_flow, tukey_sl2_flow}` transparently.
- **Gate 5 (Matched Causal Bond-Memory Fork on Corrupted Open $W=30$, `n = 20`):**
  - From the settled living bond vector $K_{\mathrm{settled}}$ of `live_conf_sl2`, drop an identical fresh random state $(x_0, y_0, \lambda_0, \tilde b_0)$ onto the same corrupted graph under: (a) `preserved_k_held` ($K = K_{\mathrm{settled}}$, frozen $\dot K = 0$), (b) `scrambled_k_held` ($K = \pi(K_{\mathrm{settled}})$ deterministic permutation, frozen $\dot K = 0$), (c) `live_fork` ($K(0) = K_{\mathrm{settled}}$, living $\dot K \neq 0$ with soft-start relaxation), and (d) `restored_k` (genuine NPZ serialization + zero-step restart restoration check across all state components and capital).
  - Pass criteria: `preserved_k_held` beats `scrambled_k_held` on held-out accuracy ($\bar d \ge 0.20$), ordering ($\bar d \ge 0.05$), and `lam_max_err` reduction ($p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$ for all three); `live_fork` beats `scrambled_k_held` on held-out accuracy ($p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$, $\bar d \ge 0.20$); `restored_k` state and capital diff $= 0.0$ on $20/20$ worlds.
- **Gate 6 (Joint Adelic Crystal $\mathrm{Aff}^+(\mathbb{R}) \times SO(8)$, $20\%$ added lies, `n = 16`):**
  - `live_adelic` achieves mean `arch_held_acc` $\ge 0.75$, `order_acc` $\ge 0.90$, `fin_held_acc` $\ge 0.75$, shared lie cauterization $W_{\mathrm{sh,lie}}/W_{\mathrm{sh,true}} \le 0.20$; beats `frozen_k_adelic` on BOTH `arch_held_acc` and `fin_held_acc` ($p_{\mathrm{Holm}} < 0.01$, $\mathrm{CI}_{\mathrm{lo}} > 0$, $\bar d \ge 0.15$ each). Also reports `decoupled_places` and held-out Archimedean multiplicative log-ratio self-consistency (with valid-edge count `adelic_log_ratio_n_valid`, distinct from a global product-formula test) transparently.

**Falsification Rule:** Any registered gate that fails its pre-registered threshold or statistical test is reported verbatim as `FAIL` with full per-world receipts — zero post-hoc editing of thresholds, seeds, or exclusion of failing worlds.
