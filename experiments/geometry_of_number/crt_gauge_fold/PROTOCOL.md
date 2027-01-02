# Experiment `R-J26` Protocol — Compact `O(log M)` Nonlinear Living Gauge Fold vs. the Nonlocal CRT Screening Wall

**Status:** Pre-registered confirmatory protocol (Frontier #3 of the Compact Polynomial-in-$\log M$ Classical Factoring Program)
**Trunk lineage:** `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) $\to$ `R-J16`/`R-J17` (linear Fourier compression & nonlocal Weyl screening walls on `O(M)` rings) $\to$ `R-J23` (`K ← K*` zero-knob uniform equilibrium reset) $\to$ `R-J24` (compact prime-base lattice + Schnorr–Ducas smoothness cliff) $\to$ `R-J25` (compact carry-coupled bit oscillators + clause starvation & binary spin-glass wall) $\to$ `R-J26` (`CrtGaugeFold.lean`, 6 kernel-checked Lean 4 theorems, `0 sorry`, standard axioms only).
**Standing philosophy:** Pure coupled-oscillator physics, math, and geometry (`CliffordMotherPrimitive` + `Foundation.CLR`, zero neural networks, zero training, zero prime-base sieve, zero binary carry chain).

---

## 1. Scientific Hypotheses & Honest Scope

Eliminating both prime-base smoothness sieves (`R-J24`) and binary carry chains (`R-J25`), we test compact `O(log M)` living `Foundation.CLR` gauge folds directly on the Chinese Remainder Theorem product manifold $\mathbb{Z}/M\mathbb{Z} \cong \mathbb{Z}/p\mathbb{Z} \times \mathbb{Z}/q\mathbb{Z}$ using a randomly shifted, randomly permuted **equispaced `p/6 × q/6` CRT torus subgrid** of `L = 36` distinct residues scrambled across $[0, M)$ (`rp_k = (rp0 + round(k*p/6)) mod p`, `rq_k = (rq0 + round(k*q/6)) mod q`, Nyquist-matched to the 3-harmonic oracle `{q, 2q, 3q}` / `{p, 2p, 3p}` so inter-coset separations satisfy $|\Delta r_p|/p \ge 1/6$ and $|\Delta r_q|/q \ge 1/6$; `L = 36 << M` for all `16..36`-bit semiprimes):

1. **Uncloaked Oracle Living `Foundation.CLR` CRT Seam Tearing (Lean Thms 4 & 5):**
   - Under the oracle $p$-folded gauge ($\xi \in \{q, 2q, 3q\}$), living `Foundation.CLR` (`dK/dt ≠ 0`) autonomously locks intra-$p$-coset bonds to $K^*(5)$ while melting frustrated cross-coset bonds down to the floor (`K_intra / K_inter >= 10,000x`, `AUROC >= 0.99`, exact top-bond `gcd = p` on `32/32` worlds), whereas static `frozen_K` (`dK/dt = 0`) stays flat (`1.0x`, `AUROC = 0.50`).
2. **Non-Stationary Factor Switch (`p -> q`) on Identical 36 Probes & `R-J23` Zero-Knob Reset (Lean Thm 4 & `R-J23`):**
   - Switching the **exact same 36 probes** from the oracle $p$-fold (Epoch 1) to the oracle $q$-fold (Epoch 2) forces every new intra-$q$-column bond to start from a dead cross-$p$-row bond (`K ≈ 1e-6`).
   - Unreset `living_no_reset` remains trapped in the Gronwall dead-bond regime (`mean K_intra_q < 1e-3 K*`), buried under `1%` Gaussian conductance readout noise (`σ_meas = 0.01`), whereas `R-J23` uniform reset `K ← K*` (`living_reset`, preserving relaxed phases `th_ep1`) resurrects `K_intra_q > 0.70 K*`, holds `noisy AUROC >= 0.99`, and extracts BOTH factors `(p, q)` on `32/32` worlds.
3. **Exact Archimedean Blind Multi-Harmonic Coset-Orthogonality Screening Wall (Lean Thms 2 & 5):**
   - Removing the oracle and replacing it with 3 distinct blind nonlinear multi-harmonic gauge folds (`blind_B8`, `blind_B32`, and `iterQuad`-composed nonlinear `blind_quad_nl`, all with bandwidth $B < \min(p, q)$) confirms Lean Theorem 2: exact coset sums vanish to machine epsilon (`<= 1e-11` vs. oracle `1.0`), living bond-weight `AUROC` collapses from `1.000` to chance (`[0.45, 0.55]`), blind intra-coset couplings melt alongside cross-coset bonds (`mean K_intra < 0.10 K*`, `median ratio <= 2.0`), and blind multi-harmonic probe selection gives no above-chance `p`-seam enrichment (`ratio ∈ [0.85, 1.15]`).
4. **Non-Archimedean `gcd` Readout, Invariant `p`-Seam Locking & Exact `Θ(M^{1/4}) = Θ(2^{b/4})` Birthday Wall (Lean Thms 1 & 3):**
   - Exact iterated quadratic CRT decoupling (`iterQuad`) paired with non-Archimedean Floyd `gcd(|x_t - x_{2t}|, M)` factors `32/32` held-out semiprimes from `16` to `36` bits (`M` up to `~6.8 × 10^{10}`), with `log2(steps_to_factor)` scaling cleanly at the classical birthday slope **`[+0.18, +0.32]` bits⁻¹** (centered on theoretical `+0.25 bits⁻¹ = log2(M^{1/4}) / log2(M)`).

---

## 2. Locked World Split & Disjoint Seed Contract

- **DEV seed range (strictly excluded from confirmatory):** `1_326_000 .. 1_329_999` (`dev_probe_rj26*.py`).
- **CONFIRMATORY held-out seed range (strictly disjoint):** `2_600_000 .. 2_699_999`.
- **SMOKE seed range (disjoint from DEV and CONFIRMATORY):** `9_260_000 .. 9_260_999`.

### Locked 32-World Confirmatory Matrix (`--confirm`, 32 Strictly Distinct Balanced Semiprimes)

| Arm | Total bits (`2n`) | Factor bits (`n`) | Compact probes `L` | Distinct worlds | Integration steps/epoch | Floyd `iterQuad` starts |
|---|---:|---:|---:|---:|---:|---:|
| `crt_16b` | `16` | `8` | `36` (`6 × 6` grid) | `6` | `1000` | `32` |
| `crt_20b` | `20` | `10` | `36` (`6 × 6` grid) | `6` | `1000` | `32` |
| `crt_24b` | `24` | `12` | `36` (`6 × 6` grid) | `6` | `1000` | `32` |
| `crt_28b` | `28` | `14` | `36` (`6 × 6` grid) | `6` | `1000` | `32` |
| `crt_32b` | `32` | `16` | `36` (`6 × 6` grid) | `4` | `1000` | `32` |
| `crt_36b` | `36` | `18` | `36` (`6 × 6` grid) | `4` | `1000` | `32` |

---

## 3. Fixed Physics & Integrator Parameters (No Per-World Tuning)

- Coordination $r_{\text{eff}} = 5.0$, equilibrium $K^*(5) \approx 1.474270$ (`18`-stage Gauss CF, `<= 6.7e-16`), `K_floor = 1e-6`.
- Compact graph: complete undirected graph $K_{36}$ ($E = 630$ edges) over `36` distinct residues forming a randomly shifted, randomly permuted **equispaced `p/6 × q/6` CRT torus subgrid** (`rp_k = (rp0 + round(k*p/6)) mod p`, `rq_k = (rq0 + round(k*q/6)) mod q`, lifted via CRT into $\mathbb{Z}/M\mathbb{Z}$). This equispacing is Nyquist-matched to the 3-harmonic Dirichlet oracle so all distinct cosets lie at separation $\ge 1/6$ where $h_{\text{ora}} \le 0$ ($\alpha_e = \pi$).
- Gauge twist from harmonic set $S$: $h_e = \frac{1}{|S|} \sum_{\xi \in S} \cos\!\left(\frac{2\pi ((\xi (y_i - y_j)) \bmod M)}{M}\right)$, mapped smoothly to $\alpha_e = \pi \cdot \mathrm{clip}(1 - h_e, 0, 1) \in [0, \pi]$.
  - Oracle $p$-fold: $S_p = \{q, 2q, 3q\}$ (`y = x`).
  - Oracle $q$-fold: $S_q = \{p, 2p, 3p\}$ (`y = x`).
  - Blind $B=8$: $S = \{1, \dots, 8\}$ (`y = x`).
  - Blind $B=32$: $S = \{1, \dots, 32\}$ (`y = x`).
  - Blind nonlinear `iterQuad` fold (`blind_quad_nl`): $S = \{1, \dots, 16\}$ evaluated on $y = f_3^{(2)}(x)$ where $f_3(z) = (z^2 + 3) \bmod M$.
- Integrator: `n_steps = 1000`, `dt = 0.05`, `eta_th = 0.20` (step `dt * eta_th / L`, keeping bond melting ahead of repulsive phase slingshot so Epoch-1 inter-row phases remain inside the `arccos(4/5)` supercritical basin for Epoch-2 `R-J23` recovery), `eta_K = 0.80`, zero-planted-label initial phase `th0 ~ Uniform(-0.25, 0.25)` shared identically across all methods on each world.
- Epoch 2 (`p -> q` switch): starts from the exact Epoch-1 relaxed phases `th_ep1` (`living_no_reset` keeps `K_ep1`; `living_reset` applies `R-J23` zero-knob uniform reset `K ← K*`).
- Conductance readout noise test (Epoch 2): deterministic `σ_meas = 0.01` additive Gaussian measurement noise applied identically to final Epoch-2 bond weights `K_ep2` of both `living_no_reset` and `living_reset`.
- Blind search enrichment test (`crt_16b + crt_20b`, 12 worlds): `512` trials/world; each trial draws `2L = 72` strictly distinct uniform residues in $\mathbb{Z}/M\mathbb{Z}$ (without replacement), selects top `L = 36` by blind potential $\sum_{\xi=1}^{8} \cos(2\pi \xi x / M)$ vs. first `L = 36` uniform random, and counts exact $p$-seam collision pairs ($x_i \equiv x_j \pmod p$).
- Separate `inv_continuous_capital_lyapunov` verifies Lean Thm 4a on the exact unclipped, zero-noise autonomous ODE (`200` steps, `dt = 1e-4`, `gaugeFoldCapital(t_{s+1}) >= gaugeFoldCapital(t_s) - 1e-12`).

---

## 4. Pre-Registered Primary Gates, Statistical Tests & Exact Invariants

All paired tests use one-sided paired sign-flip permutation tests (exact $2^n$ for $n \le 16$, deterministic `100,000` sign-flips for $n > 16$) with Holm–Bonferroni adjustment within each gate family.

### Gate G1 — Uncloaked Oracle Living `Foundation.CLR` CRT Seam Tearing vs. `frozen_K` (Holm family $m = 2$)
1. `g1_oracle_living_separation`: Under oracle $p$-fold, `K_intra / K_inter >= 10,000x` AND `AUROC(K_end) >= 0.99` on `32/32` worlds (`p_holm < 1e-4` paired on `AUROC_ora - AUROC_frz`).
2. `g1_oracle_top_bond_factor_extraction`: Top-weight surviving living bond extracts exact `p = gcd(|x_i - x_j|, M)` on `32/32` worlds, AND `mean(K_intra) > 0.90 * K*` while `mean(K_inter) < 1e-4 * K*` on `32/32` worlds (`p_holm < 1e-4` paired on `(K_intra - K_inter)_ora` vs `frozen_K`).

### Gate G2 — Non-Stationary Factor Switch (`p -> q`): Gronwall Dead-Bond Trap vs. `R-J23` Reset (Holm family $m = 3$)
1. `g2_unreset_dead_bond_trap`: Under `living_no_reset`, Epoch-2 `mean(K_intra_q) < 1e-3 * K*` on `32/32` worlds AND median noisy (`σ_meas = 0.01`) AUROC `<= 0.60` (`p_holm < 1e-4` below `living_reset` noisy AUROC).
2. `g2_reset_resurrects_q_factor`: Under `R-J23` `living_reset`, Epoch-2 `mean(K_intra_q) > 0.70 * K*` AND `K_intra_q / K_inter_q >= 10,000x` on `32/32` worlds (`p_holm < 1e-4` on `K_intra_q_rst - K_intra_q_no`).
3. `g2_reset_noisy_recovery_and_both_factors`: Under `1%` conductance readout noise, `living_reset` achieves `noisy AUROC >= 0.99` on `32/32` worlds AND exact top-bond recovery of BOTH factors `(d_ep1 == p, d_ep2 == q)` on `32/32` worlds (`p_holm < 1e-4` on `log10(ratio_rst / ratio_no)`).

### Gate G3 — Exact Archimedean Blind Multi-Harmonic Coset-Orthogonality Screening Wall (Holm family $m = 3$)
1. `g3_exact_coset_orthogonality_gap`: On `32/32` worlds, exact oracle $\xi = q$ coset mean `|mean_ora - 1.0| <= 1e-12` while all blind harmonics $1 \le \xi \le 16$ satisfy `max |coset_mean| <= 1e-11` (Lean Thms 2 & 5).
2. `g3_blind_living_folds_screened`: Across all 3 blind living folds (`blind_B8`, `blind_B32`, `blind_quad_nl`), `mean AUROC ∈ [0.45, 0.55]`, `median(K_intra / K_inter) <= 2.0`, AND `mean(K_intra) < 0.10 * K*` (blind living `CLR` melts intra-coset bonds alongside cross-coset bonds rather than crystallizing the seam), and oracle `AUROC` strictly beats each blind fold (`p_holm < 1e-4` for all 3 paired tests).
3. `g3_blind_gauge_search_zero_enrichment`: Across `crt_16b + crt_20b` (`12` worlds × `512` trials), blind multi-harmonic probe selection achieves total `p`-seam collision ratio `blind / rand ∈ [0.85, 1.15]` (no `> 15%` enrichment over random).

### Gate G4 — Non-Archimedean `gcd` Readout, Invariant Factor-Seam Locking & Exact `Θ(M^{1/4}) = Θ(2^{b/4})` Birthday Wall
1. `g4_iterquad_full_factoring_and_seam_lock`: Exact `iterQuad` Floyd `gcd` factors `32/32` held-out semiprimes (`16..36` bits) AND verifies exact post-collision invariant `fac`-seam locking (`fac ∈ {p, q}`, `20` steps) on `32/32` worlds.
2. `g4_exact_birthday_quarter_bit_slope`: Across the `6` bit-length rungs (`16..36` bits), OLS slope of `log2(arm_median_steps)` vs `bits` lies strictly in **`[+0.18, +0.32]` bits⁻¹** (centered on theoretical `+0.25`) AND `arm_median_steps(36b) >= 10.0 * arm_median_steps(16b)`.

### Exact Invariants (`5/5` Required)
1. `inv_primality_distinct_and_crt_grid`: `32` strictly distinct `M = p * q`, exact `n`-bit odd primes `p < q`, and `36` distinct residues per world forming an exact equispaced `p/6 × q/6` CRT torus subgrid.
2. `inv_exact_factors_and_seam_lock`: Every reported factor `1 < d < M`, `M % d == 0`; exact CRT `iterQuad` decoupling verified on `32/32` worlds.
3. `inv_exact_coset_orthogonality`: Machine-precision verification of Lean Thms 2 & 5 (`|ora - 1| <= 1e-12`, `max_blind <= 1e-11`) on `32/32` worlds.
4. `inv_continuous_capital_lyapunov`: Unclipped zero-noise small-`dt` (`1e-4`, `200` steps) autonomous ODE verifies `gaugeFoldCapital(t_{s+1}) >= gaugeFoldCapital(t_s) - 1e-12` and `total_gain > 0` on `32/32` worlds.
5. `inv_provenance_and_split_seal`: Disjoint seed split, clean Git `HEAD` (`git_clean == True` in `--confirm`), non-empty `pre_run_bundle_sha256`, exact recomputation from `per_world.jsonl`.
