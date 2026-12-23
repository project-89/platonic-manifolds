### Conceptual Story

**Hypothesis.** After a strong push fades on a ring of springs, can a self-adjusting wave predictor use partial, noisy motion readings to forecast how much softer the pushed side stays—and distinguish genuine local memory from twin rings that soften uniformly or snap right back?

**Outcome.** The run is clean and yields an **honest null**. The test rings behaved as intended, and the living predictor easily beat silence, frozen rings, and scrambled controls. Yet it failed every stricter gate: ignoring sensors beat using them, simpler rivals and a structure-aware filter beat it, its memory lasted far too long, and it could not separate local-memory rings from non-local twins.

**Why it happened.** Four separate effects explain the result:
- *Location came for free:* Knowing where the push landed already fixed the spatial pattern without needing sensors.
- *Late false positives:* Because the living rule tightly couples spring stiffness to how fast bonds soften per recovery cycle, avoiding early over-softening forced calibration to its slowest recovery limit—leaving memory nearly frozen and creating large late overshoots long after the true ring recovered.
- *Sensors hurt instead of helping:* Motion readings nudged the predictor toward the softer true ring, writing extra permanent softening that worsened those late overshoots so the sensor-blind twin won overall.
- *Material blindness:* Even the winning rivals hallucinated local memory on uniform and instant-return twins despite strong material cues in visible motion. Because every rule wrote local softness from drive-induced stretch rather than from prediction errors, any push left a local scar regardless of material.

**What to try next.** On the same three-material ring, decouple bond write-rate from elastic stiffness to restore a realistic recovery clock, and test one prediction-error-gated bond rule—softening only when observed motion deviates from a memoryless baseline—directly against strain-driven plasticity.

---

### Technical Details & Receipts

- **Verdict:** **CLEAN ARCHIVE — HONEST NULL VERIFIED** (`0` reachable P0/P1 defects; PIN `8a89c0b5`, ARCHIVE `faca212a`, `0` gate or comparison flips at `2x` RK substeps).
- **Independent Checks (read-only):** `lock.sha256` (`14/14`), `constraint.sha256` (`3/3`), `receipts.sha256` (`65/65`) OK; `experiments/geometry_of_number/wave_locality/run.py verify` and `check_pairs.py` pass (`128` devices, `30` Holm-adjusted comparisons, residuals `≤2.91e-8`, `max_absorbed_work_gap=0.0`).
- **Four-Axis Raw-Array Audit (`results/geometry_of_number/wave_locality/base_*`, `transplants.npz`, `development.json`):**
  1. *Location vs. sensors:* `device`, `tracking`, and `spatial` (`11/11`) pass, but `forced_cosine=0.9986` (`cosine=0.9986`). `observations` (`0/2`) fails: `open` (`0.639`) beats `live` (`0.683`, `61–45`, `p_holm=1.0`), driven by `gap120` (`3.954` vs `5.507`, `99–17`; `gap10` is `0.493` vs `0.511`, `64–47`).
  2. *Late false positives & metrics:* `live` hits the `tau=192` ceiling (`k0=0.9`, `drag=0.12`). True local `D` RMS decays `0.0101→0.00639→0.00133`; `live` rises `0.00305→0.00365→0.00386` (written/true bond norm `0.25→0.50→2.78`), failing `continued` (`0/2`). Pooled MSE masks `gap120` (`9.1%` share vs `74.2%` at `gap10`), while rare intact carryover cancellations skew mean normalized loss (`scaled`: median `0.265`, mean `0.625`, max `12.33`).
  3. *Material discrimination:* Conditioning visible histories carry median matched-filter SNR `54.1` (local–shared) and `64.8` (local–instant). Yet `live`, `relax` (`0.282`), and `ekf` (`0.248`) all hallucinate twin memory (twin/local RMS `0.95–1.10`; `ekf` `difference_shared=1.309`, `limit_false_shared=6/128`).
  4. *`ResponseConstraint.lean` scope:* Standard axioms only (`constraint_lean.log`). Proves an exact pristine (`z=0`), matched-modulus (`M`) recovery-unit rate bound (`S_live > 4(1-M) > S_source`), not a trajectory or `z>0` risk bound. Indeed, `scaled` (`a=0.45`, `tau=6.0`) trades `M`-matching to fix recovery (`gap120=0.529`, reset loss `0.258`, `separate_shared=0.804`, `124/128` wins) at the cost of intact carryover outliers.
- **Strongest Caveat:** Strain-driven updates (and `ekf`'s hard-coded local `z` ODE, `q_z=0.001`) write local scars from the known push on every material, so passing `spatial` cannot test sensor-driven material inference.
- **Next Discriminating Experiment:** One small locked test on the same paired ring pitting decoupled-scale strain-driven `CLR` (`a=0.45`, `tau≈6`) against one innovation-gated local bond update (driven by observed-minus-elastic residual) across `local`, `shared`, and `instant` at gaps `10, 40, 120`.
