# R-X8 · The Bird Returning to a River After a Flood

**HYPOTHESIS.** On an anonymous relational world (no supplied coordinates, no supplied distance metric, no supplied rule or regime menu), a genuinely coupled living oscillator lattice (`CliffordMotherPrimitive` spins on $S^3$ + dipole centering + Nematic Lohe isotropy + shifted-nucleation `CliffordCLR` + living Kuramoto posture oscillator) can simultaneously:

1. Self-organize the hidden landmark manifold from anonymous transitions alone,
2. Reject contradictory flood shortcuts via instantaneous coherence-gated plasticity ($\langle q_u, q_v\rangle \le 0 \implies \dot K_{uv} \le 0$), preserving the landmark manifold while its living posture flips to predict unseen distant crossings, and
3. Recover rapidly when the flood recedes — beating cumulative, sliding-window, exponentially discounted, multi-hop diffusion, and static spectral count baselines, as well as matched ungated CLR, ungated Hebbian, forgetting-Hebbian, frozen-bond, frozen-spin, mean-matched, and scrambled-bond ablations.

---

## 1. How This Study Tests Coherence Ascent

- **Dynamics:**
  - **Evolving state:** $N = 16$ free unit-sphere quaternion spins $q_i(t) \in S^3 \subset \mathbb{R}^4$ (`CliffordMotherPrimitive`) plus one free living posture phase $\psi(t) \in S^1$.
  - **Adaptive couplings:** Symmetric nonnegative bond strengths $K_{ij}(t) \ge 0$ on all $\binom{16}{2} = 120$ unordered pairs, initialized at $K_{ij}(0) = 0$.
  - **Update law:** Before seeing $v_t$ from current room $u_t$, the organism commits a proper probability forecast $\hat P_t(w \mid u_t) \propto \exp(\beta_{\text{read}}\sin(\psi_t)\langle q_{u_t}, q_w\rangle)$ over $w \neq u_t$. After $v_t$ is revealed:
    1. **Living posture ascent** ($\tau_p = 1.0$, 4 RK4 steps):
       $$\dot\psi = -k_{\text{post}}\sin(\psi - c_t) - k_{\text{zero}}\sin\psi, \qquad c_t = \mathrm{clip}\!\left(\langle q_{u_t}, q_{v_t}\rangle - \frac{1}{N-1}\sum_{w \neq u_t}\langle q_{u_t}, q_w\rangle, -1, 1\right).$$
    2. **Stage 1 — Sensory phase pull** ($\tau_1 = 0.8$, $S = 12$ RK4 steps, fixed $K$, external sensory bridge $k_{\text{obs}} = 1.5$ on edge $(u_t, v_t)$):
       $$\dot q_i = \mathrm{proj}_{T_{q_i}}\!\left(\sum_{j} K^{\text{eff}}_{ij} q_j - \gamma_1 \sum_j q_j - \gamma_2 \sum_j \langle q_i, q_j\rangle q_j\right).$$
    3. **Stage 2 — Joint spin + shifted-nucleation `CliffordCLR` ascent** ($\tau_2 = 0.6$, $S = 12$ RK4 steps, $k_{\text{obs}} = 1.5$ on $(u_t, v_t)$):
       Spins follow $\dot q_i$ above while the active bond obeys exact projected shifted-nucleation `CliffordCLR`:
       $$\dot K_{uv} = \eta\left[R_{S^3}(K_{uv} + k_{\text{obs}})\langle q_u, q_v\rangle - \frac{2 K_{uv}}{r}\right], \qquad R_{S^3}(z) = \frac{I_2(2z)}{I_1(2z)},$$
       projected onto $K_{uv} \ge 0$ (which implements zero effective mobility on the blocked boundary branch $K_{uv} = 0, \dot K_{uv} < 0$).
    4. **Stage 3 — Autonomous settling** ($\tau_3 = 1.0$, $S = 12$ RK4 steps, $k_{\text{obs}} = 0$, fixed $K$).
  - **Locked physical constants (never tuned on dev or eval):**
    $D = 4$, $\gamma_1 = 0.5$, $\gamma_2 = 0.5$, $k_{\text{obs}} = 1.5$, $\eta = 5.0$, $r = 12.0$, $k_{\text{post}} = 0.22$, $k_{\text{zero}} = 0.05$, $\beta_{\text{read}} = 4.0$, $S = 12$ RK4 substeps per stage (refined check $S = 24$).
- **Capital & External Work:**
  - Across all stages, the single global manifold free coherence capital uses the fixed maintenance reference $k_{\text{obs}} = 1.5$:
    $$F_{\text{man}}(Q, K; u, v, k_{\text{on}}) = \frac{1}{2}\sum_{i,j} K_{ij}\langle q_i, q_j\rangle + k_{\text{on}}\langle q_u, q_v\rangle - \frac{\gamma_1}{2}\left\|\sum_i q_i\right\|^2 - \frac{\gamma_2}{4}\|Q^\top Q\|_F^2 - \frac{1}{2}\sum_{i,j} U_{\text{obs}}(K_{ij}),$$
    where $U_{\text{obs}}(K) = \int_0^K \frac{2s}{r R_{S^3}(s + k_{\text{obs}})}\,ds$ (24-point Gauss–Legendre quadrature).
  - The posture free capital is $F_{\text{post}}(\psi; c) = k_{\text{post}}\cos(\psi - c) + k_{\text{zero}}\cos\psi$.
  - Both exact continuous-time ascent balances ($\dot F_{\text{man}} \ge 0$, $\dot F_{\text{post}} \ge 0$), instantaneous coherence-gated nucleation/flood rejection at $K = 0$ (conditional on current alignment $c(t) \le 0$), the reduced symmetrically anchored pair phase boundary ($A > 2 k_{\text{obs}}$), and posture external work $k_{\text{post}}(\cos(\psi - c_1) - \cos(\psi - c_0))$ are machine-checked in `experiments/geometry_of_number/river_flood_proof/RiverAscent.lean` against Foundation pin `bd996ab3879e9ecc0c87df4bdaac0313d886297e`.
  - Runtime accounting tracks autonomous capital gain, sensory-bridge external work, posture clamp external work, and intervention work separately and verifies exact global conservation for both manifold (`< 1e-10`) and posture (`< 1e-12`).
  - Encounter-level diagnostics explicitly record how often flood encounters begin at $c \le 0$, remain at $c \le 0$ after Stage 1, and stay unbonded ($K_{uv} = 0$) vs nucleate.
- **Consequence:** Independent online next-room prediction loss committed strictly before feedback, plus post-flood structural preservation of the hidden landmark geometry $\rho_{\text{ring}}$ measured after completing all 40 flood transitions (`t = 84`). A rise in $F$ earns zero credit on its own.

---

## 2. World, Regimes, and Disjoint Splits

- **Hidden world:** An anonymous cycle $\mathbb{Z}_{16}$ ($N = 16$ rooms) with secret per-episode permutation $\pi_e \in S_{16}$. No coordinates, distances, or labels ever enter any reader.
- **Markov transition law** (no self-loops, $\beta = 2.5$):
  - `near`: $P(v \mid u) \propto \exp(+\beta \cos(2\pi d_{\text{ring}}(u, v)/N))$,
  - `far`: $P(v \mid u) \propto \exp(-\beta \cos(2\pi d_{\text{ring}}(u, v)/N))$,
  - `uniform`: $P(v \mid u) = 1/(N-1)$.
- **Walk length:** $T = 120$ transitions ($121$ visited room IDs). Evaluation window excludes initial cold-start warm-up $t < 20$.
- **Four balanced primary modes:**
  - `0: steady_near` — `near` for $t \in [0, 120)$,
  - `1: switch_near_far` — `near` for $t < t_{\text{sw}}$, unannounced switch to `far` for $t \ge t_{\text{sw}}$ with $t_{\text{sw}} \sim \mathrm{Uniform}\{45,\dots,64\}$,
  - `2: river_flood_return` — `near` on transitions $0..44$ (45 transitions), flood `far` on transitions $45..84$ (40 transitions), return `near` on transitions $85..119$ (35 transitions),
  - `3: steady_uniform` — `uniform` for $t \in [0, 120)$ (null control).
- **Strictly disjoint seed splits (fail-closed seed & walk-hash disjointness verified at runtime):**
  - `dev`: $64$ episodes ($16$ per mode), seeds `120001..120064`. Used exclusively for symmetric hyperparameter selection of non-oscillator baselines and ungated controls (at the exact same `substeps = 12` operating point).
  - `eval` (locked confirmatory): $160$ episodes ($40$ per mode), seeds `121001..121160`. Never opened before clean Git lock and pre-run adversarial review clearance.
  - `reverse` (secondary honesty diagnostic, reported separately without gating primary verdicts): $40$ episodes ($20$ `steady_far`, $20$ `far -> near -> far`), seeds `122001..122040`, testing reverse-start asymmetry explicitly.

---

## 3. Symmetric Competitors and Causal Controls

All blind arms receive the exact same anonymous walk array `(n, 121)` and deterministic per-episode initialization seeds bound to original episode indices.

### Non-Oscillator Baselines (Hyperparameters Tuned Symmetrically on `dev` Only)
1. `uniform`: Exact uniform distribution over $N-1$ non-self rooms.
2. `cum_counts`: Cumulative symmetric pairwise transition counts $C_{uv} + s$.
3. `ewma_counts`: Exponentially discounted symmetric pairwise transition counts $C \leftarrow (1-\alpha) C + \mathbb{1}_{(u,v)}$.
4. `sliding_counts`: Sliding-window pairwise transition counts over the last $W$ transitions.
5. `diffusion_kernel`: Multi-hop heat kernel $\exp(\tau(P_{\text{disc}} - I))$ on discounted transition counts (transitive non-oscillator structural baseline).
6. `spectral_counts`: Online 2D normalized-adjacency spectral embedding of discounted/cumulative transition counts + EWMA alignment posture.

### Living-Lattice Arms and Causal Ablations
7. `live`: Full coupled $S^3$ Nematic Lohe + shifted-nucleation `CliffordCLR` + living Kuramoto posture ($S = 12$ RK4 substeps).
8. `live_fine`: Refined integrator ($S = 24$) on original confirmatory episodes `0..3, 40..43, 80..83, 120..123` (16 total), preserving exact original `episode_ids` and compared directly against `eval` `live`.
9. `ungated_clr`: Matched continuous RK4 + identical $R_{S^3}(K + k_{\text{obs}})$ mobility + identical $-2K/r$ maintenance + identical Stage 1–3 schedule, replacing ONLY alignment cosine $\langle q_u, q_v\rangle$ in Stage 2 by dev-selected constant $c_{\text{const}} \in \{0.5, 0.75, 1.0\}$. Surgically isolates coherence gating.
10. `hebbian`: Ungated cumulative bond increment ($K_{uv} \leftarrow \min(K_{uv} + \delta_H, r/2)$; $\delta_H$ tuned on `dev` at $S = 12$).
11. `ewma_hebbian`: Forgetting ungated bonds ($K \leftarrow (1-\alpha_H) K$, then $+ \delta_H$; $\alpha_H, \delta_H$ tuned on `dev` at $S = 12$).
12. `frozen_k`: Frozen couplings ($\eta = 0$, $K \equiv 0$, spins still evolve under $k_{\text{obs}}$ + Nematic Lohe). Isolates $\dot K \neq 0$.
13. `frozen_q`: Frozen spins ($\dot Q \equiv 0$, spins remain at initial $S^3$ vectors while `CliffordCLR` runs). Isolates coupled spin motion $\dot Q \neq 0$.
14. `mean_matched_k`: Causal intervention immediately after completing transition 44 (all 45 pre-flood transitions finished, before forecasting transition 45): replace all off-diagonal $K_{ij}$ with that episode's exact off-diagonal mean $\bar K$.
15. `scrambled_k`: Causal intervention immediately after completing transition 44: permute upper-triangle bond ownership across edges (exact same bond-weight multiset, scrambled assignments).
16. `restored_k`: Apply the exact inverse edge permutation immediately after scrambling after transition 44; must reproduce `live` bit-for-bit.

---

## 4. Metrics, Inference, and Pre-Registered Pass/Fail Gates

For every episode $e$ and step $t \ge 20$, compute:
- **Primary forecast loss:** Exact expected KL divergence $D_{\text{KL}}(P_{\text{true}}(\cdot \mid u_t) \| \hat P_t(\cdot \mid u_t))$ in nats.
- **Realized forecast loss:** Online cross-entropy $-\ln \hat P_t(v_t \mid u_t)$ on the actual next room $v_t$.
- **Window aggregates (independent episode-level units):**
  - `all`: all 160 episodes, $t \in [20, 120)$.
  - `geo_all`: 120 geometric episodes (modes 0, 1, 2), $t \in [20, 120)$.
  - `steady_near`: mode 0, $t \in [20, 120)$.
  - `switch_post`: mode 1, $t \in [t_{\text{sw}} + 5, 120)$.
  - `flood_mid`: mode 2, $t \in [50, 85)$.
  - `return_immediate` (exploratory diagnostic): mode 2, $t \in [85, 90)$ (first 5 transitions after flood recedes).
  - `return_post`: mode 2, $t \in [90, 120)$.
  - `steady_uniform`: mode 3, $t \in [20, 120)$.
- **Structural landmark preservation (mode 2):** Pearson correlation $\rho_{\text{ring}}(Q)$ between upper-triangle spin Gram matrix $\langle q_{\pi(a)}, q_{\pi(b)}\rangle$ and true ring cosines $\cos(2\pi d_{\text{ring}}(a, b)/16)$ captured after completing transition 44 (`pre-flood`, all 45 near transitions) and after completing transition 84 (`end of flood`, all 40 flood transitions).

**Statistical inference procedure:**
- **Statistical null:** Deterministic two-sided **stratified studentized null-centered paired bootstrap** ($B = 100{,}000$ draws, $p = (1 + \#\{|T^*| \ge |T_{\text{obs}}|\})/(B + 1)$) testing the composite mean null $H_0: \sum_g w_g \mathbb{E}[\Delta_g] = 0$ with fixed registered stratum weights $w_g = n_g / n$ (preserving exact mode proportions on pooled windows `all` and `geo_all`, and reducing to single-stratum studentized paired bootstrap on single-mode windows), with step-down **Holm–Bonferroni** family-wise adjustment within each gate.
- **Why studentized within-mode centering (and finite-sample honesty):** Resampling within-stratum centered residuals $z_{g,i} = d_{g,i} - \bar d_g$ yields the pivotal statistic $T^* = (\hat\mu^* - \hat\mu)/\widehat{\mathrm{SE}}^*$, which is algebraically invariant to opposing nonzero stratum means summing to zero (crucial when pooling `steady_uniform` with geometric regimes) and requires neither sign-flip symmetry nor homogeneous stratum distributions. This procedure is asymptotically pivotal ($O(n^{-1})$ second-order accurate under finite fourth moments) rather than finite-sample exact; secondary descriptive Wilcoxon signed-rank $p$-values are also recorded for completeness.
- **Effect-size requirement (separate from the zero-mean null):** Each gated comparison must satisfy *both* Holm-adjusted $p < 0.01$ *and* observed paired mean saving $\ge$ its pre-registered margin.
- **Confidence intervals:** 100,000-draw stratified studentized bootstrap-$t$ 95% CIs (`ci95`, directly dual to the primary test) alongside stratified percentile 95% CIs (`ci95_percentile`).

- **Gate 1 (Physics, Conservation, & Numerical Integrity):**
  - `live` satisfies $\min \Delta F_{\text{man}} \ge -10^{-7}$ across all 3 stages, $\min \Delta F_{\text{post}} \ge -10^{-12}$, global manifold balance error $< 10^{-10}$, and global posture balance error $< 10^{-12}$.
  - `restored_k` equals `live` bit-for-bit (`max|diff| == 0.0`).
  - `live_fine` ($S = 24$) on the exact 16 original confirmatory episodes matches `eval` `live` ($S = 12$) with `coarse_vs_eval_max_diff == 0.0`, `max|dP| < 2e-3`, and `max|dKL| < 5e-4`.
- **Gate 2 (Advantage Over ALL Non-Oscillator Baselines):**
  - `live` strictly beats EVERY non-oscillator baseline (`uniform`, `cum_counts`, `ewma_counts`, `sliding_counts`, `diffusion_kernel`, `spectral_counts`) on `all` (mean saving $\ge 0.03$ nats, $p_{\text{holm}} < 0.01$) AND on `switch_post`, `flood_mid`, and `return_post` (mean saving $\ge 0.02$ nats on each, $p_{\text{holm}} < 0.01$), with realized online log-loss confirming strict advantage on `all` ($p_{\text{holm}} < 0.01$).
- **Gate 3 (Causal Necessity of Coupled Living Dynamics & Bond Identity):**
  - `live` strictly beats `frozen_k`, `frozen_q`, `mean_matched_k`, and `scrambled_k` on `geo_all`, `switch_post`, `flood_mid`, and `return_post` (mean saving $\ge 0.05$ nats on each, $p_{\text{holm}} < 0.01$).
- **Gate 4 (Coherence-Gated Flood Survival vs Matched Ungated CLR, Hebbian, & Forgetting Hebbian):**
  - `live` strictly beats `ungated_clr`, `hebbian`, and `ewma_hebbian` on `switch_post`, `flood_mid`, and `return_post` (mean saving $\ge 0.04$ nats on each, $p_{\text{holm}} < 0.01$), AND preserves strictly higher end-of-flood landmark correlation $\rho_{\text{ring}}$ (after transition 84) on mode 2 (mean advantage $\ge +0.15$, $p_{\text{holm}} < 0.01$).
  - *Honest scope note:* On `steady_near` (no flood), ungated rules may match or outperform `live`; Gate 4 specifically tests flood survival and post-flood recovery.
- **Gate 5 (Null Safety on Uniform Walks):**
  - On `steady_uniform`, `live` achieves mean KL $\le 0.10$ nats and strictly beats `cum_counts`, `ewma_counts`, `sliding_counts`, and `diffusion_kernel` ($p_{\text{holm}} < 0.01$).

---

## 5. Kill Conditions and Reproducibility

- Failing **any** of Gates 1–5 records an explicit `FAIL` verdict without post-hoc threshold edits or seed replacement.
- Every confirmatory run, `--check` verification, and full `--replay` binds `--repo` strictly to the executing checkout `ROOT`, requires `HEAD` to match the pinned/archived commit with zero dirty files under `river_flood/` and `river_flood_proof/`, verifies `pre_run_bundle_sha256` before entering `process()`, writes raw per-episode arrays, `receipts.sha256`, and `runtime.json`, passes dual-mode (`python3 -B` and `python3 -B -O`) unit tests, and undergoes fresh cold-start pre-run and post-run adversarial audits.
