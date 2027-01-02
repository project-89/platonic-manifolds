# Experiment `R-J24` Protocol — Compact Logarithmic Prime-Base Lattice Factoring on Living `Foundation.CLR`

**Status:** Pre-registered confirmatory protocol (Frontier #1 of the Compact Polynomial-in-$\log M$ Classical Factoring Program)
**Trunk lineage:** `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) $\to$ `R-X11` (`PrimeTower.lean`, logarithmic prime ruler $\lambda_p = \log p$ & Lorentzian clash) $\to$ `R-J16`/`R-J17` (`O(M)` linear-ring & nonlocal CRT screening walls) $\to$ `R-J23` (living `Foundation.CLR` + zero-knob equilibrium reset $K \leftarrow K^*$) $\to$ `R-J24` (`PrimeLatticeFactoring.lean`, 6 kernel-checked Lean 4 theorems, `0 sorry`, standard axioms only).
**Standing philosophy:** Pure coupled-oscillator physics, math, and geometry (`CliffordMotherPrimitive` + `Foundation.CLR`, zero neural networks, zero training).

---

## 1. Scientific Hypotheses & Honest Scope

We test a two-sided falsifiable hypothesis directly anchored to our Lean 4 spine (`experiments/geometry_of_number/prime_lattice_factoring_proof/PrimeLatticeFactoring.lean`):

1. **Positive Compact-Dimension & Living-Lattice Hypothesis (Lean Thms 1, 2, 4, 5):**
   - Leaving `R-J16`'s $O(M)$ modular ring for a compact dimension-$(k+1)$ logarithmic prime-base lattice ($k = O(\log M) \ll M$) enables **end-to-end `GF(2)` factorization** of balanced semiprimes $M = p q$ ($p, q > p_k$, zero trial division possible) using only $k = 22\text{--}26$ oscillators.
   - Inside unimodular LLL-reduced coordinates ($e = z U$, $|\det U| = 1$, where the effective log-ruler $\text{eff\_log} = U \log p$ is compressed to $O(1/C)$), **Living `Foundation.CLR` (`dK/dt ≠ 0`) + `R-J23` Zero-Knob Uniform Equilibrium Reset (`K ← K*`)** autonomously melts half-integer quantization ridges ($K_{\text{int}} \to 0$ when $\cos(2\pi z_i) \le 0$, Thm 5a), strictly beating matched-start **Frozen-$K$ (`dK/dt = 0`)** on median log-clash $|\delta|$, median residue $\log_2|u - v M|$, and per-unique-candidate smooth-relation yield, while `R-J23` reset escapes the dead-bond Gronwall trap (Thm 5b) to snap final integer lock-in `dist_to_Z` strictly sharper than unreset living `CLR` (`living_no_reset`) and preserve higher unique attractor diversity.
   - **Zero-LLL raw $\mathbb{R}^k$ control (`raw_living_reset`):** Explicitly quantifies the geometric gain of unimodular LLL basis compression ($|\det U| = 1$): even if raw $\mathbb{R}^k$ living `CLR` can occasionally factor at 20 bits via small-norm hits, unimodular compression cuts median log-clash $|\delta|$ by $> 10^3\times$, shrinks median $\log_2|u - v M|$ by $> 3$ bits, and boosts smooth-relation yield by $> 2\times$.
2. **Honest Obstruction Hypothesis (Lean Thm 3 — Schnorr–Ducas Precision-Smoothness Barrier):**
   - Because $|u - v M| \approx v M |\delta|$ and $v \ge 2^{\sum_{e_i < 0} |e_i|}$ (Thm 3), increasing $C$ to shrink $|\delta|$ simultaneously increases $\|e\|_1$ and $v$. Consequently, across $20 \to 44$ bits, median $\log_2|u - v M|$ still grows linearly with $\log_2 M$ and smooth-relation yield over compact $k = O(\log M)$ bases collapses sharply at $36\text{--}44$ bits — empirically confirming Ducas (2021) and Lean Theorem 3 without exaggerating polynomial-time classical factoring.

---

## 2. Locked World Split & Disjoint Seed Contract

- **DEV exploration seed range (strictly excluded from confirmatory runs):** `1_310_000 .. 1_319_999` (`dev_probe.py`, `dev_probe_v2.py`, `dev_probe_v3.py`, `dev_probe_v4.py`).
- **CONFIRMATORY held-out seed range (disjoint, never touched during DEV):** `2_400_000 .. 2_499_999`.
- **SMOKE seed range:** `9_240_000 .. 9_240_999` (disjoint from both DEV and CONFIRMATORY).

### Locked 32-World Confirmatory Matrix (`--confirm`)

Every world generates a deterministic balanced semiprime $M = p \cdot q$ (exact bit-length `bits` or `bits - 1`, deterministic Miller–Rabin + trial primality verified, $p \neq q$, $\min(p, q) > p_k$ enforced).

| Arm | Bit-length | Worlds | Compact dim $k$ ($p_k$) | Precision $C$ | SymPy ZZ LLL bases (`delta = 99/100`) | Parallel trajectories / base | Methods evaluated |
|---|---:|---:|---:|---:|---:|---:|---|
| `factoring_20b` | `20` | `10` | `22` (`79`) | $10^4$ | `16` | `128` | `babai_same_bases`, `local_round`, `frozen_K`, `living_no_reset`, `living_reset`, `raw_living_reset` |
| `factoring_24b` | `24` | `6` | `26` (`101`) | $10^5$ | `28` | `128` | `babai_same_bases`, `local_round`, `frozen_K`, `living_no_reset`, `living_reset` |
| `wall_28b` | `28` | `4` | `30` (`113`) | $10^6$ | `4` | `128` | `babai_same_bases`, `local_round`, `frozen_K`, `living_no_reset`, `living_reset` |
| `wall_32b` | `32` | `4` | `34` (`139`) | $10^7$ | `4` | `128` | `babai_same_bases`, `local_round`, `frozen_K`, `living_no_reset`, `living_reset` |
| `wall_36b` | `36` | `4` | `40` (`173`) | $10^8$ | `4` | `128` | `babai_same_bases`, `local_round`, `frozen_K`, `living_no_reset`, `living_reset` |
| `wall_44b` | `44` | `4` | `48` (`223`) | $10^{10}$ | `4` | `128` | `babai_same_bases`, `local_round`, `frozen_K`, `living_no_reset`, `living_reset` |

All continuous methods (`local_round`, `frozen_K`, `living_no_reset`, `living_reset`) receive **bit-identical initial coordinates `z0`** around each reduced basis's `c_babai` (slot `0` = exact `z_ls`; slots `1..2k` = single-mode half-integer ridge kicks `±Uniform(0.45, 0.75)`; remaining slots = two-mode ridge kicks `±Uniform(0.45, 0.75)`, plus tiny symmetry-breaking jitter `N(0, 0.05)`).

---

## 3. Fixed Integrator Parameters (No Per-World Tuning)

- Coordination $r_{\text{eff}} = 5.0$, equilibrium $K^* = K^*(5) \approx 1.474270$ solved once from $R_0(K^*) = 2 K^* / 5$.
- `mu_norm = 2.0`, `int_weight = 0.45` (Stage 1) $\to$ `0.90` (Stage 2), `log_weight = 8.0`, `eta_x = 0.025`, `eta_K = 0.90`, `dt = 0.02`, `n_stage1 = 280`, `n_stage2 = 180`, `K_floor = 1e-12`, gradient norm clip `40.0`.
- Natural geometric Lorentzian scale: $\sigma_{\text{start}} = 1.0 \|\text{eff\_log}\|_2 \to \sigma_{\text{mid}} = 0.20 \|\text{eff\_log}\|_2 \to \sigma_{\text{end}} = 0.04 \|\text{eff\_log}\|_2$ (exact cancellation-free shift $\delta = \delta_{\text{anchor}} + dz \cdot \text{eff\_log}$ using 60-digit `mpmath` for $\delta_{\text{anchor}}$ and $\text{eff\_log}$). During the first third (`s < n_steps // 3`) of each stage, a symmetric warm-start trust-region width floor $s_{\text{eff}} = \max(\sigma, 0.5 |\delta|)$ prevents Lorentzian flat-tail vanishing for all continuous methods identically (`frozen_K`, `living_no_reset`, `living_reset`, `raw_living_reset`); `inv_continuous_capital_lyapunov` separately verifies the exact unclipped, fixed-$\sigma$, unit-weight autonomous ODE of Lean Theorem 4b.
- `R-J23` Zero-Knob Uniform Equilibrium Reset (between Stage 1 and Stage 2, for `living_reset` only): `K_int[:] = K*`, `K_log[:] = K*`, keeping relaxed coordinates `dz` untouched.

---

## 4. Pre-Registered Primary Gates, Statistical Tests & Exact Invariants

All hypothesis tests use **paired exact Monte-Carlo / exhaustive sign-flip permutation tests** (one-sided in the pre-registered direction, exact enumeration when $n \le 16$, deterministic `100,000` sign-flips when $n = 32$) with **Holm–Bonferroni multiplicity adjustment** within each gate family.

### Gate G1 — Compact-Dimension End-to-End `GF(2)` Factorization & Zero-LLL Control (Holm family $m = 2$)
1. `g1_factor_rate_20b`: `living_reset` factors $\ge 9/10$ held-out 20-bit semiprimes ($k = 22$).
2. `g1_factor_rate_24b`: `living_reset` factors $\ge 5/6$ held-out 24-bit semiprimes ($k = 26$).
3. `g1_beats_babai_factoring`: Across Arms A+B (`16` worlds), `living_reset` multi-trajectory neighborhood extraction from fixed LLL bases strictly exceeds single-point `babai_same_bases` factoring rate (`p_Holm < 0.05`, exact paired sign-flip on factoring indicators).
4. `g1_unimodular_beats_raw_zero_lll`: Across Arm A (`10` 20-bit worlds), unimodular LLL `living_reset` beats the zero-LLL `raw_living_reset` control by `>= 1000x` smaller median log-clash `|δ|`, `<= -3.0` bits smaller median residue `log2|u - vM|`, AND `>= 2.0x` higher smooth-relation yield (`p_Holm < 0.01`, exact paired sign-flip on smooth yield), while transparently reporting `raw_living_reset`'s raw 20-bit factoring rate.

### Gate G2 — Living `Foundation.CLR` Ridge-Softening & Basin-Funneling Advantage over Frozen-$K$ (`32` Worlds, Holm family $m = 3$)
1. `g2_autonomous_ridge_softening`: Pre-reset `min(K_int) < 0.10 * K*` AND scale-invariant mean softened ridge bonds per trajectory `k * frac_soft >= 0.80` (with `frac_soft = mean(K_int < 0.5 * K*)`) on `32/32` worlds under `living_reset` (while `frozen_K` stays identically at `K*` with `frac_soft == 0.0`).
2. `g2_clash_reduction`: Across all `32` worlds, paired median ratio `med|d_log|(living_reset) / med|d_log|(frozen_K) <= 0.85` AND `p_Holm < 1e-4` (paired sign-flip on scale-invariant `log(med_clash_living) - log(med_clash_frozen)`).
3. `g2_residue_reduction`: Across all `32` worlds, paired median difference `med_log2w(living_reset) - med_log2w(frozen_K) <= -1.20` bits AND `p_Holm < 1e-4`.
4. `g2_smooth_yield_gain`: Across Arms A+B (`16` smooth-bearing worlds), paired median ratio `yield(living_reset) / yield(frozen_K) >= 1.25` AND `p_Holm < 1e-3`, where `yield = smooth_unique / unique_e`.

### Gate G3 — `R-J23` Zero-Knob Equilibrium Reset (`K ← K*`) Dead-Bond Trap Escape (`32` Worlds)
1. `g3_sharper_integer_lock`: Across all `32` worlds, `dist_to_Z(living_reset) < dist_to_Z(living_no_reset)` on `32/32` worlds, median ratio `<= 0.78`, AND `p_Holm < 1e-4`.
2. `g3_higher_diversity`: Across all `32` worlds, paired median ratio `uniq(living_reset) / uniq(living_no_reset) >= 1.08` AND `p_Holm < 1e-4`.

### Gate G4 — Honest Verification of Lean Theorem 3 (Schnorr–Ducas Precision-Smoothness Barrier)
1. `g4_babai_residue_linear_growth`: OLS slope of `med_log2w(babai_same_bases)` vs `bits` across all `32` worlds (`20..44` bits) is `>= 0.50` bits/bit.
2. `g4_living_residue_linear_growth`: OLS slope of `med_log2w(living_reset)` vs `bits` across all `32` worlds (`20..44` bits) is `>= 0.60` bits/bit.
3. `g4_l1_norm_growth`: Mean `med_l1(babai_same_bases)` at `44` bits exceeds mean at `20` bits by `>= 4.0` (confirming Thm 3c denominator growth).
4. `g4_smooth_yield_collapse`: Mean smooth yield of `living_reset` at `44` bits is `<= 0.15 * mean_yield(20b)` AND `0/4` 44-bit worlds factor (`0%`).

### Exact Invariants (`5/5` Required)
1. `inv_primality_and_base_separation`: Every world $M = p q$ has exact primes $p < q$, $p \cdot q = M$, and $p > p_k$.
2. `inv_unimodular_basis_exact`: Every SymPy `U` checked exact `|det(U)| == 1` and `U @ B_int == B_red_int`.
3. `inv_exact_factor_and_smooth_relations`: Every reported factor $d$ satisfies `1 < d < M` and `M % d == 0`; every recorded smooth relation satisfies exact Python `int` equality `|u - v M| == ∏ p_i^{f_i}` (or direct nontrivial `gcd(|u - v M|, M)`).
4. `inv_continuous_capital_lyapunov`: Unclipped small-`dt` continuous-time micro-trajectory (`200` steps, `dt = 1e-4`, fixed $\sigma$) verifies monotonic Free Coherence Capital ascent `F(t_{s+1}) >= F(t_s) - 1e-12` (Lean Thm 4b empirical verification).
5. `inv_provenance_and_split_seal`: Disjoint seed range verified, clean Git `HEAD` (`git_clean == True`, relaxed only in `--smoke` DEV mode), non-empty `pre_run_bundle_sha256` recorded, and exact summary/Holm recomputation from `per_world.jsonl`.
