# R-X16 Formal Proof Packet — `OneWaveBridge.lean`

> **Epistemic Tier:** `PROVEN (Lean 4)` · `13` declarations · `0 sorry` · axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]` · pinned directly to `Foundation` commit `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`.

This packet machine-checks the mathematical spine of **Experiment R-X16 (The One-Wave Bridge — Intrinsic Gauge-Wave Adelic Coupling, Closing Gap 4 / R-G6)**:

1. **`skew_exp_transpose_and_orthogonal`** — For any skew-symmetric $\Omega \in \mathfrak{so}(D)$ ($\Omega^\top = -\Omega$) and $t, s \in \mathbb{R}$, $\exp(t\Omega)^\top = \exp(-t\Omega)$, $\exp(t\Omega) \in O(D)$, and $\exp((s-t)\Omega) = \exp(s\Omega)\exp(-t\Omega)$.
2. **`one_wave_demodulation_identity`** — Defining co-moving demodulated arrows $U_i = \exp(-x_i \Omega) Q_i$, $\|U_i\|^2 = \|Q_i\|^2$ and $\langle Q_j, \exp((x_j - x_i)\Omega) Q_i \rangle = \langle U_j, U_i \rangle$.
3. **`one_wave_alignment_bounds`** — For unit arrows $Q_i \in S^{D-1}$, $|c^{\text{wave}}_{ij}| \le 1$, with $c^{\text{wave}}_{ij} = 1 \iff U_j = U_i$.
4. **`one_wave_full_gauge_invariance`** — Simultaneous exact invariance of `waveAlign` and `oneWaveCapital` under open-line translation, open-line dilation $(x, \Omega) \mapsto (sx, s^{-1}\Omega)$, compact orthogonal rotation $(Q, \Omega) \mapsto (VQ, V\Omega V^\top)$, and anonymous symbol relabeling $\pi \in S_W$.
5. **`one_wave_exact_crystal_lock`** — For any affine open crystal $x_i = x_0 + a n_i$ ($a \neq 0$) and exponential compact crystal $Q_i = \exp(n_i A) q_0$, $\Omega^* = a^{-1} A \in \mathfrak{so}(D)$ collapses all demodulated arrows onto one constant beam and achieves $c^{\text{wave}}_{ij} = 1$ globally.
6. **`one_wave_sieve_strict_peak_and_two_way_translation`** — When distinct compact arrows are separated ($\langle Q_i, Q_j \rangle < 1$), sweeping $\psi(x) = \exp(x\Omega^*) \hat q_0$ yields a unique strict maximum $+1$ at $x_i$ (`Q → x` Wave-Sieve localization) and uniquely recovers $Q_i$ from $x_i$ (`x → Q` zero-shot translation).
7. **`one_wave_capital_global_upper_bound`** — Exact resting-bond upper bound on `oneWaveCapital`, attained at $c^{\text{wave}} \equiv 1, K^{\text{wave}} \equiv K^*(r)$.
8. **`trivial_wave_clr_starvation`** — Whenever distinct compact arrows satisfy $\langle Q_j, Q_i \rangle \le c_{\max} < 4/r$, living Foundation CLR strictly starves every off-diagonal wave spring ($\operatorname{clrDrift} < 0$) at the trivial zero-frequency wave $\Omega = 0$.
9. **`wave_local_principal_ball_no_aliasing`** — Inside the principal ball $0 < a\omega < \pi$, the nearest-neighbor alignment $\theta \mapsto \cos(a(\theta - \omega))$ has strictly positive derivative on $[0, \omega)$ (zero phase-wrapping local maxima).
10. **`wave_multiplier_harmonic_integer_comb`** — Continuous dilation and residue-permuted waves differ by the exact factor $e^{i 2\pi q t}$ ($mk = qN + r_{\text{mod}}$), equaling $1 \iff q t \in \mathbb{Z}$.
11. **`reawaken_preserves_positivity`** — Clamping bonds from below via $\max(K, k_{\text{floor}})$ ($k_{\text{floor}} > 0$) preserves strict positivity unconditionally without altering already-strong bonds.
12. **`clr_bond_dissipation_nonneg`** — Exact nonnegative pointwise CLR bond dissipation $\operatorname{clrMobility}(\eta, K)(c - \Phi'_r(K))^2 \ge 0$.
13. **`one_wave_autonomous_joint_ascent`** — Conditional nondecreasing ascent (`MonotoneOn F_tot (Set.Icc t₀ T)`) for any trajectory on $[t_0, T]$ satisfying the assumed chain-rule derivative decomposition for $F_{\text{tot}} = F_{\text{ar}} + F_{\text{fi}} + F_{\text{wave}}$ with nonnegative geometric/carrier dissipation and living Foundation CLR on all three independent positive spring families (numerical verification of that derivative balance on the implemented RK2 trajectories is audited separately in Gate 1).

## Re-Verification Command
```bash
python3 -B experiments/geometry_of_number/one_wave_bridge_proof/check.py \
  --foundation <path-to-foundation-at-18f6765b3>
```
