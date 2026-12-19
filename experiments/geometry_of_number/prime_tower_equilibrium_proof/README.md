# Experiment R-X13 Lean 4 Proof Packet (`PrimeTowerEquilibrium.lean`)

**Tier:** `PROVEN (Lean 4)` (`15` public declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only).  
**Foundation Pin:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`lean-toolchain = leanprover/lean4:v4.31.0-rc1`).

## Normalization & Python-to-Lean Correspondence

- **Maintenance cost lower limit:** `Foundation.Rung0.JointCoherenceAscent.clrCost r K` integrates `Φ_r'(s) = 2s / (r R_0(s))` from `1` to `K`, whereas `prime_tower_equilibrium/physics.py:clr_cost_exact` integrates from `0` to `K`. At `r = 5`, the exact constant offset is `∫_0^1 Φ_5'(s) ds ≈ 0.8325353744` per bond. This additive constant cancels identically from all derivatives, relative surpluses (`clr_resting_surplus_closed_form_bound`), work balances `ΔF`, and fixed-graph comparisons.
- **Compact Gram coupling convention:** In `Foundation.faithfulGaugeCapital`, the scalar parameter `γ₂` corresponds to Python `g2 / N`.

## Theorem Inventory (With Exact Conditions & Scope)

1. `clr_fixed_point_exists_unique` — For any `r > 4`, there exists a unique aligned CLR resting bond `K*(r) > 0` solving `R_0(K*) = 2 K* / r`.
2. `clr_edge_capital_global_max_at_rest` — For aligned edges (`c = 1`) and `r > 4`, `K ↦ K - Φ_r(K)` attains its unique global maximum on `(0, ∞)` at `K*(r)`.
3. `clr_edge_capital_strict_antitone_below_threshold` — Whenever an edge satisfies `c < 4/r`, its instantaneous CLR drift `R_0(K) c - 2 K / r` is strictly negative for all `K > 0` (so `K ↦ c K - Φ_r(K)` is strictly antitone on `(0, ∞)`).
4. `clr_resting_surplus_closed_form_bound` — Exact zero-integral **relative** resting surplus bound for `0 < ε ≤ K*(r)`: `(K*(r) - Φ_r(K*(r))) - (ε - Φ_r(ε)) ≤ (1 - 4/r) K*(r) + ε (4/r + 1)` (invariant to the integration lower limit of `Φ_r`).
5. `faithful_lie_cauterization_from_separation` — Conditional instantaneous lie cauterization: assuming exact true transport `R_op Q_src = Q_true_dst` with orthogonal `R_op` and pairwise site separation `⟨Q_i, Q_j⟩ < 4/r` for `i ≠ j`, every planted lie `(src, wrong_dst, op)` (`wrong_dst ≠ true_dst`) has alignment `< 4/r` and strictly negative instantaneous CLR drift for all `K > 0`.
6. `degree_scaled_global_quotient_dominance` — Conditional global dominance on `Foundation.faithfulGaugeCapital`: assuming exact true-edge alignment (`c = 1`) for the faithful configuration, prescribed resting/starved bonds (`K*` on true edges, `ε` on lies), site separation, bulk-penalty ordering (`hbulk`), and positive log-partition gap `Δ_log > 0`, the faithful configuration strictly beats the collapsed quotient shadow whenever $\gamma_d > \frac{\beta \rho_{\mathrm{lie}} s_{\mathrm{bound}}}{2 \Delta_{\log}} \bar{d}$ (where $\rho_{\mathrm{lie}} = |E_{\mathrm{lie}}|/E$ and $\bar{d} = 2E/N$). The extensive factor $N$ cancels identically between $|E_{\mathrm{lie}}|$ and $N (\gamma_d/\beta)\Delta_{\log}$, while $\Delta_{\log}$ itself still depends weakly on $N$/modulus. For the `Z_42` witness (`m = 2`, `ρ_lie = 45/225 = 0.20`), this worst-case sufficient bound requires $\alpha > 0.407033$ as $\varepsilon \to 0^+$, so the experimental operating point $\alpha_{\mathrm{eq}} = 0.25$ is tested as an empirical hypothesis (`HYPOTHESIS → MEASURED`).
7. `autonomous_degree_scaled_compact_ascent_on_interval` — At constant $\gamma_d = \gamma_{d,\mathrm{eq}}$ (`Ẇ ≡ 0`), living compact `SO(D) × S^{D-1}` solutions of the Foundation faithful-gauge ODE maintain `K_e(t) > 0` on `[0, T]` and satisfy `MonotoneOn` free coherence capital ascent on `[0, T]`.
8. `primorial30_minimax_cosine_29_div_59` — Constructive unit-sphere witness for $\mathbb{Z}_{30} = \mathbb{Z}_2 \times \mathbb{Z}_3 \times \mathbb{Z}_5$ in $S^7 \subset \mathbb{R}^8$ proving the upper bound $\max_{x \neq y} \langle Q_{30}(x), Q_{30}(y) \rangle \le 29/59 < 4/5$ (a constructive upper-bound witness, not a universal optimality lower bound over all embeddings).
9. `z42_so10_orth_and_det_one` — Constructive $\mathbb{Z}_{42} = \mathbb{Z}_2 \times \mathbb{Z}_3 \times \mathbb{Z}_7$ operators `RAdd42 k`, `RMul5_42`, and `RMul11_42` are all orthogonal with `det = +1` (live in `SO(10)`).
10. `z42_multipliers_commute_and_clash` — Exact commuting multiplicative subgroup (`RMul5_42 * RMul11_42 = RMul11_42 * RMul5_42`) and non-Abelian affine semidirect twists (`RMul5_42 * RAdd42 1 = RAdd42 5 * RMul5_42`, `RMul11_42 * RAdd42 1 = RAdd42 11 * RMul11_42`).
11. `primorial42_minimax_cosine_43_div_85` — Constructive unit-sphere witness for $\mathbb{Z}_{42}$ in $S^9 \subset \mathbb{R}^{10}$ proving the upper bound $\max_{x \neq y} \langle Q_{42}(x), Q_{42}(y) \rangle \le 43/85 < 4/5$ (constructive upper-bound witness, not a universal optimality lower bound).
12. `z42_unit_and_exact_transport` — `Q42 x` lies on `S^9` and obeys exact `+k`, `*5`, and `*11` transport in `SO(10)`.
13. `adelic_shared_align_abs_le_one` — Coupled shared-bond alignment `c_sh = (c_ar + c_fi)/2` satisfies `|c_sh| ≤ 1`.
14. `adelic_coupled_first_law_pointwise` — Conditional coupled Adelic first law: given the fixed-bond geometric derivative identities (`D_ar + Ẇ_σ` for the Archimedean sector and `D_fi` with zero compact work `Ẇ_fi ≡ 0` for the autonomous finite-place sector), driving shared living bonds `K_sh` by `(c_ar + c_fi)/2` and place-specific bonds by their CLR drifts yields the exact pointwise coupled first law with the factor-of-2 shared-bond dissipation term `2 ∑ η_K R_0(K_sh) (Φ'_r(K_sh) - c_sh)²` and `dF_adelic/dt ≥ Ẇ_σ`. (The full coupled RK2 work balance is verified numerically to `≤ 1e-2` in Gate 1c.)
15. `adelic_coupled_interval_pos_and_post_cool_ascent` — Proves automatic `[0, T]` positivity of all shared and place-specific living bonds via the linear positivity barrier, and `MonotoneOn` free-capital ascent on `[T_cool, T]` given the pointwise nonnegative post-cooling total derivative on `[T_cool, T]`.

## Verification

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/prime_tower_equilibrium_proof/check.py --foundation /path/to/foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/prime_tower_equilibrium_proof/check.py --foundation /path/to/foundation
```
