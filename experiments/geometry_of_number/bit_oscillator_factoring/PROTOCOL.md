# Experiment `R-J25` Protocol — Compact `O(log M)` Carry-Coupled Bit-Oscillator Multiplication on Living `Foundation.CLR` + `R-J23` Reset

**Status:** Pre-registered confirmatory protocol (Frontier #2 of the Compact Polynomial-in-$\log M$ Classical Factoring Program)
**Trunk lineage:** `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) $\to$ `R-J16`/`R-J17` (`O(M)` linear-ring & nonlocal CRT screening walls) $\to$ `R-J23` (`K ← K*` uniform equilibrium reset) $\to$ `R-J24` (compact prime-base lattice + honest verification of Schnorr–Ducas smoothness cliff at 44 bits) $\to$ `R-J25` (`BitOscillatorFactoring.lean`, 6 kernel-checked Lean 4 theorems, `0 sorry`, standard axioms only).
**Standing philosophy:** Pure coupled-oscillator physics, math, and geometry (`CliffordMotherPrimitive` + `Foundation.CLR`, zero neural networks, zero training, zero prime-base smoothness sieve).

---

## 1. Scientific Hypotheses & Honest Scope

Directly following `R-J24`'s confirmation of the prime-base smoothness cliff, we test a smoothness-free, exact-multiplication substrate using only $4n - 5 = O(\log M)$ continuous oscillators ($2(n-2)$ interior $U(1)$ phase-encoded bits $b(\theta) = (1 - \cos\theta)/2 \in [0, 1]$ with fixed odd/MSB boundary bits $p_0 = q_0 = p_{n-1} = q_{n-1} = 1$, plus $2n - 1$ interior carry oscillators $c_1, \dots, c_{2n-1}$ with $c_0 = c_{2n} = 0$, coupled across $2n$ Lorentzian column-conservation residuals $\Delta_t = S_t(p, q) + c_t - m_t - 2 c_{t+1}$):

1. **Compact Smoothness-Free Factoring & Carry Quantization (Lean Thms 1 & 2):**
   - Living $4n - 5$ carry-coupled oscillators factor held-out `10`-, `12`-, `14`-, and `16`-bit balanced semiprimes end-to-end without any prime base or lattice reduction.
   - Integer carry quantization (`carry_w = 0.12`) strictly outperforms free continuous real carries (`free_carry_abl`, `carry_w = 0`) because unquantized carries allow parity errors to leak exponentially as fractional carries ($0.5, 0.25, \dots$).
2. **Living `Foundation.CLR` Ridge-Melting Advantage over Frozen-$K$ (Lean Thms 4 & 5a):**
   - Autonomous half-bit/half-carry ridge softening (`dK/dt ≠ 0`) strictly boosts solve rates over matched-start, matched-noise `frozen_K` (`dK/dt = 0`) across the `10`–`16`-bit solvable band.
3. **Honest Clause-Starvation Obstruction vs. `R-J23` Reset & Dual-Sign Clause Memory (Lean Thm 5b):**
   - Unreset `Foundation.CLR` (`living_no_reset`) starves violated column couplings ($|\Delta_t| \ge \sigma \implies c_{\text{col}} \le 0 \implies K_{\text{col}} \to 0$), inflating final column residuals $|\Delta|_1$ severely above `frozen_K`.
   - Periodic `R-J23` zero-knob uniform resets (`living_reset`, $K \leftarrow K^*$) strictly rescue column residuals below `living_no_reset`, while dual-sign living clause pressure (`living_mem_dual`, growing $K_{\text{col}}$ on violated clauses while keeping `Foundation.CLR` ridge-melting on bits and carries) eliminates clause starvation completely.
4. **Honest Exponential Spin-Glass Scaling Wall (Lean Thm 3):**
   - Across `10` $\to$ `24` bits, BOTH continuous living oscillators AND instant-carry discrete simulated annealing (`discrete_sa`) exhibit exponential decay of solve probability with bit length — establishing honestly that living plasticity yields a real constant-factor gain in the small-bit regime without flattening the exponential spin-glass barrier of binary multiplication.

---

## 2. Locked World Split & Disjoint Seed Contract

- **DEV seed range (strictly excluded from confirmatory):** `1_325_000 .. 1_329_999` (`dev_probe_rj25*.py`).
- **CONFIRMATORY held-out seed range (strictly disjoint, never touched in DEV):** `2_500_000 .. 2_599_999`.
- **SMOKE seed range:** `9_250_000 .. 9_250_999` (disjoint from DEV and CONFIRMATORY).

### Locked 32-World Confirmatory Matrix (`--confirm`, 32 Strictly Distinct Balanced Semiprimes)

| Arm | Total bits (`2n`) | Factor bits (`n`) | Compact oscillators (`4n - 5`) | Distinct worlds | Parallel trajectories `B` | Integration steps `n_steps` | Reset period `reset_every` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bit_10b` | `10` | `5` | `15` | `6` | `512` | `1400` | `280` |
| `bit_12b` | `12` | `6` | `19` | `6` | `512` | `1600` | `320` |
| `bit_14b` | `14` | `7` | `23` | `6` | `512` | `1800` | `360` |
| `bit_16b` | `16` | `8` | `27` | `6` | `1024` | `2000` | `400` |
| `bit_20b` | `20` | `10` | `35` | `4` | `512` | `2400` | `480` |
| `bit_24b` | `24` | `12` | `43` | `4` | `512` | `2800` | `560` |

Every world evaluates 6 methods: the 5 continuous oscillator modes (`frozen_K` mode 0, `living_no_reset` mode 1, `living_reset` mode 2, `living_mem_dual` mode 3, `free_carry_abl` mode 4) share bit-identical initial phases `(th_p0, th_q0)`, initial carries `c0`, and disjoint Weyl-strided SplitMix64+Box-Muller thermal draws (`min_step_distance = 2^48 + 1` between every trajectory pair); the matched-step instant-carry `discrete_sa` baseline starts from the exact rounded initial bits `(bp0, bq0)` of `(th_p0, th_q0)`. All 6 methods latch exact factor hits on the identical every-20-step + final-step readout cadence (never at `t = 0`).

*(Note on `bit_10b`: only $\binom{5}{2} = 10$ distinct odd 5-bit balanced semiprimes exist over $\{17, 19, 23, 29, 31\}$, so `bit_10b`'s 6 confirmatory worlds are strictly disjoint from DEV/SMOKE in seeds, initial states, and noise streams, while sampling from that finite 10-semiprime universe.)*

---

## 3. Fixed Integrator Parameters (No Per-World Tuning)

- Coordination $r_{\text{eff}} = 5.0$, equilibrium $K^*(5) \approx 1.474270$ (`18`-stage Gauss CF, `<= 6.7e-16`), `K_floor = 1e-6`.
- Step & mobilities: `dt = 0.04`, `eta_x = 0.25`, `eta_c = 0.40`, `eta_K = 0.80`, `bit_w = 0.25`, `carry_w = 0.12` (`0.0` in `free_carry_abl`), `col_w = 2.5`, gradient norm clip `25.0`.
- Schedules (symmetric across all continuous methods): Lorentzian width $\sigma(s) = 2.0 \cdot (0.35 / 2.0)^{\text{frac}}$ with trust-region slope floor $s_{\text{eff}} = \max(\sigma, 0.5 |\Delta|)$; quantization ramp $q_{\text{ramp}}(s) = 0.5 + 1.0 \cdot \text{frac}$; thermal noise $T_{\text{noise}}(s) = 0.08 \cdot (1 - 0.85 \cdot \text{frac})$.
- `living_reset` & `free_carry_abl` apply `R-J23` zero-knob uniform reset `Kp = Kq = Kc = Kcol = K*` every `reset_every = n_steps // 5` steps (preserving relaxed phases and carries).
- `living_mem_dual` uses standard `Foundation.CLR` on `(Kp, Kq, Kc)` and bounded self-amplifying unsatisfied-clause pressure $\dot K_{\text{col}, t} = \eta_K \big(4 \cdot \frac{1 - c_{\text{col}, t}}{2} K^* - 0.6 (K_{\text{col}, t} - K^*)\big)$ clipped to $[0.5 K^*, 8.0 K^*]$.
- Separate `inv_continuous_capital_lyapunov` verifies Lean Thm 4b on the exact unclipped, fixed-$\sigma$, zero-noise, unit-weight autonomous ODE (`200` steps, `dt = 1e-4`, `F(t_{s+1}) >= F(t_s) - 1e-12`).

---

## 4. Pre-Registered Primary Gates, Statistical Tests & Exact Invariants

All paired tests use one-sided paired sign-flip permutation tests (exact $2^n$ enumeration for $n \le 16$, deterministic `100,000` sign-flips for $n > 16$) with Holm–Bonferroni adjustment within each gate family.

### Gate G1 — Compact Smoothness-Free Factoring & Carry Quantization (Holm family $m = 1$)
1. `g1_factor_rate_10b_12b`: Both `living_reset` and `living_mem_dual` factor `12/12` held-out `10`-bit + `12`-bit semiprimes.
2. `g1_factor_rate_16b`: `living_mem_dual` factors $\ge 5/6$ held-out `16`-bit semiprimes (`27` oscillators).
3. `g1_quantized_beats_free_carry`: Across all `24` solvable-band worlds (`10b..16b`), `living_reset` (`carry_w = 0.12`) strictly exceeds `free_carry_abl` (`carry_w = 0`) on solve rate (`median ratio >= 1.25` AND `p_Holm < 0.01`, scale-balanced paired sign-flip on `log((sr_rst + 1e-4) / (sr_fre + 1e-4))`).

### Gate G2 — Living `Foundation.CLR` Ridge-Melting Advantage over Frozen-$K$ (Holm family $m = 2$)
1. `g2_autonomous_bit_softening`: Pre-reset `min(K_bit) < 0.05 * K*` on `32/32` worlds for both `living_reset` and `living_mem_dual` (while `frozen_K` equals `K*` identically).
2. `g2_living_reset_beats_frozen`: Across all `24` solvable-band worlds (`10b..16b`), `living_reset` beats `frozen_K` on paired solve rate (ratio of means `mean(sr_rst) / mean(sr_frz) >= 1.25` AND `p_Holm < 1e-3`, paired sign-flip on `log((sr_rst + 1e-4) / (sr_frz + 1e-4))`).
3. `g2_living_mem_dual_beats_frozen`: Across all `24` solvable-band worlds (`10b..16b`), `living_mem_dual` beats `frozen_K` on paired solve rate (ratio of means `mean(sr_mem) / mean(sr_frz) >= 1.25` AND `p_Holm < 1e-3`, paired sign-flip on `log((sr_mem + 1e-4) / (sr_frz + 1e-4))`).

### Gate G3 — Lean Theorem 5b Clause Starvation vs. `R-J23` Reset & Dual-Sign Clause Memory (`14` Hard Worlds `16b+20b+24b`, Holm family $m = 3$)
1. `g3_unreset_clause_starvation`: Under `living_no_reset`, `kcol_min_pre < 0.05 * K*` on `14/14` worlds AND `med_res_l1(living_no_reset) / med_res_l1(frozen_K)` has median `>= 1.60` (`p_Holm < 1e-3`).
2. `g3_reset_rescues_starvation`: `living_reset` lowers `med_res_l1` below `living_no_reset` (`median ratio <= 0.85`, `p_Holm < 1e-3`) AND raises `kcol_end` above `living_no_reset` on `14/14` worlds.
3. `g3_dual_memory_eliminates_starvation`: `living_mem_dual` holds `kcol_end > 1.5 * K*` on `14/14` worlds AND cuts `med_res_l1` to `<= 0.55 * living_no_reset` (`p_Holm < 1e-3`).

### Gate G4 — Honest Verification of the Exponential Spin-Glass Scaling Barrier
1. `g4_continuous_exponential_collapse`: Across the `6` bit-length rungs (`10..24` bits), OLS slope of `log2(arm_mean_solve + 1e-4)` vs `bits` is `<= -0.40` for BOTH `living_reset` and `living_mem_dual`, AND `arm_mean_solve(24b) <= 0.01` for both.
2. `g4_discrete_sa_overhead_and_collapse`: At `16` bits, instant-carry `discrete_sa` beats `living_mem_dual` by `> 10x` (`arm_mean_solve_sa > 10 * arm_mean_solve_mem`), YET `discrete_sa` itself collapses sharply by `24` bits (`arm_mean_solve_sa(24b) <= 0.05 * arm_mean_solve_sa(10b)`).

### Exact Invariants (`5/5` Required)
1. `inv_primality_distinct_and_nbit`: `32` strictly distinct `M = p * q`, exact `n`-bit odd primes `p < q`.
2. `inv_exact_factors_and_carries`: Every reported factor `1 < d < M`, `M % d == 0`; true `(p, q)` recursive carries satisfy `c_t <= n`, `c_{2n} == 0`, `Delta_t == 0` for all `t` (Lean Thm 2).
3. `inv_cpp_vs_python_parity`: Compiled C++ kernel matches independent pure-Python reference to `<= 1e-12` on a deterministic micro-batch.
4. `inv_continuous_capital_lyapunov`: Unclipped fixed-$\sigma$, zero-noise small-`dt` (`1e-4`, `200` steps) autonomous ODE verifies `F(t_{s+1}) >= F(t_s) - 1e-12` (Lean Thm 4b) on `32/32` worlds.
5. `inv_provenance_and_split_seal`: Disjoint seed split, clean Git `HEAD` (`git_clean == True`, relaxed only in `--smoke`), non-empty `pre_run_bundle_sha256`, exact recomputation from `per_world.jsonl`.
