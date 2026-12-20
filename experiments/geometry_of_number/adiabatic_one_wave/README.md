# Experiment R-X17 — The Adiabatic One-Wave Bridge (Intrinsic Gauge-Wave Adelic Coupling)

**Status:** Pre-run specification & formal Lean 4 proof packet ready (pending fresh cross-model pre-run audit, clean Git `PIN` lock, confirmatory production execution, full `-B -O` bit-exact replay, and independent cold post-run audit).

## Documents
- **Pre-Registered Protocol:** [PROTOCOL.md](PROTOCOL.md)
- **Bit-Exact Replay Guide:** [REPLAY.md](REPLAY.md)
- **Lean 4 Formal Proof Packet (`PROVEN (Lean 4)`, `10` declarations, `0 sorry`):** [AdiabaticOneWave.lean](../adiabatic_one_wave_proof/AdiabaticOneWave.lean) · [Proof README](../adiabatic_one_wave_proof/README.md) · [Proof Receipt](../adiabatic_one_wave_proof/receipt.json)

## Explicit Scope & Non-Claims
- Builds on the `R-X16` failure autopsy by introducing universal stiffness-matched open-line mobility (`eta_u_for(W) = eta_u * 30/W`), co-evolving adiabatic RG widening with training-only window statistics and post-window living Foundation CLR (`T_kw_start = T_win_open_end = 78.0`, matched pre-autonomous open-line spring-floor maintenance `K_ar >= 0.35` at `t = 34.0`, strictly continuous-time zero-clamp zero-work autonomous window `[82.0, 102.0]`), constant `~20%` held-out cross-place correspondence sites (`6` on `Z_30`, `8` on `Z_42`), full-window autonomous RK2 refinement, and `n = 24` Primary Holm-4 gates.
- Makes **zero claim** toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula across all places.
