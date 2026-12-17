# When can a living manifold nucleate landmarks and reject flood shortcuts?

**PROVEN (Lean 4) · 31 kernel-checked declarations (`0 sorry`, standard axioms only).**

This proof packet formalizes the continuous-time and algebraic laws behind **R-X8** (*The Bird Returning to a River After a Flood*):

1. **Exact joint free coherence capital ascent (`joint_nematic_clr_ascent`):** For $N$ unit-sphere spins $q_i \in S^{D-1}$ with dipole centering $\gamma_1$, Nematic Lohe isotropy $\gamma_2$, external sensory bridge $k_{\text{obs}}$, and mobility-weighted bond plasticity $m_e \ge 0$, the exact spherical + bond ascent flow satisfies
   $$\frac{dF}{dt} = \sum_i \|\dot q_i\|^2 + \sum_e m_e \big(\langle q_{u_e}, q_{v_e}\rangle - U'_e(k_e)\big)^2 \ge 0.$$
2. **Kernel-certified $S^3$ response positivity & instantaneous coherence-gated nucleation (`I2_two_pos`, `R_S3_pos`, `nucleation_pos_iff`, `flood_rejection_at_zero`, `foundation_RS3_nucleates`):** Directly from Foundation's integral Bessel recurrence (`In_recurrence`) and sharp bound `R0_lt_half`, $R_{S^3}(k) = I_2(2k)/I_1(2k) > 0$ for all $k > 0$. Consequently, at a virgin bond $K = 0$ exposed to sensory bridge $k_{\text{obs}} > 0$, the instantaneous unprojected CLR drift is strictly positive if and only if current alignment $\langle q_u, q_v\rangle > 0$, and non-positive whenever $\langle q_u, q_v\rangle \le 0$ (where the runtime projection onto $K \ge 0$ acts as zero effective mobility on the blocked boundary branch). Whether a specific encounter remains at $\langle q_u, q_v\rangle \le 0$ after Stage-1 sensory motion is measured empirically in `river_flood/`.
3. **Reduced-pair developmental phase boundary (`mature_flood_stability_iff`, `immature_plasticity_iff`, `global_antipodal_margin`):** For a reduced model of two spins anchored symmetrically at opposing landmarks of stiffness $A$ and pulled by sensory bridge $k_{\text{obs}}$, the antipodal state is strictly unstable when $A < 2 k_{\text{obs}}$ (immature nucleation) and strictly locally stable when $A > 2 k_{\text{obs}}$ (mature flood immunity). This characterizes the reduced pair model rather than supplying a global stability theorem for the full $N$-site lattice.
4. **Living posture oscillator (`posture_ascent`, `posture_external_work`, `posture_antisymmetry`, `posture_neutral_fixed_point`):** Exact fixed-clamp ascent $\dot F_{\text{post}} = \dot\psi^2 \ge 0$, external-work handoff, odd symmetry, and unbiased neutrality at $c = 0$.

## Replay

From `platonic-manifolds/`, set `FOUNDATION` to a prebuilt checkout at `bd996ab3879e9ecc0c87df4bdaac0313d886297e`:

```sh
python3 -B experiments/geometry_of_number/river_flood_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/river_flood_proof/check.py --foundation "$FOUNDATION"
```
